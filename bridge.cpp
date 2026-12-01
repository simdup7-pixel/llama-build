#include <jni.h>
#include <string>
#include <vector>
#include <algorithm>
#include <mutex>
#include <atomic>
#include "llama.h"

static llama_model* model = nullptr;
static llama_context* ctx = nullptr;
static bool backend_siap = false;

// Pengaturan awal. Semuanya bisa diubah dari Java lewat Bridge.atur(...),
// jadi tidak perlu build ulang file ini hanya untuk mengubah angka.
static int g_ctx = 2048;      // panjang konteks (prompt + jawaban)
static int g_ubatch = 128;    // kecil = hemat RAM kerja
static int g_maks = 512;      // maksimal token jawaban
static int g_threads = 4;
static float g_temp = 0.3f;
static const int N_BATCH = 512;

static int ctx_aktif = 0;
static int batch_aktif = 0;

static std::mutex m_data;
static std::string sebagian_teks;
static std::string pesan_teks;
static std::atomic<bool> berhenti(false);
static std::atomic<bool> sibuk(false);

static void set_pesan(const std::string& s) {
  std::lock_guard<std::mutex> l(m_data);
  pesan_teks = s;
}

static void set_sebagian(const std::string& s) {
  std::lock_guard<std::mutex> l(m_data);
  sebagian_teks = s;
}

static jbyteArray ke_bytes(JNIEnv* env, const std::string& s) {
  jbyteArray r = env->NewByteArray((jsize) s.size());
  env->SetByteArrayRegion(r, 0, (jsize) s.size(), (const jbyte*) s.data());
  return r;
}

extern "C" JNIEXPORT void JNICALL
Java_com_llm_chat_Bridge_atur(JNIEnv*, jclass, jint nCtx, jint nUbatch, jint maksToken, jint threads, jfloat temp) {
  g_ctx = std::max(512, std::min((int) nCtx, 4096));
  g_ubatch = std::max(32, std::min((int) nUbatch, 512));
  g_maks = std::max(16, std::min((int) maksToken, 2048));
  g_threads = std::max(1, std::min((int) threads, 8));
  g_temp = std::max(0.0f, std::min((float) temp, 2.0f));
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_llm_chat_Bridge_pesan(JNIEnv* env, jclass) {
  std::string s;
  {
    std::lock_guard<std::mutex> l(m_data);
    s = pesan_teks;
  }
  return env->NewStringUTF(s.c_str());
}

extern "C" JNIEXPORT void JNICALL
Java_com_llm_chat_Bridge_hentikan(JNIEnv*, jclass) {
  berhenti = true;
}

extern "C" JNIEXPORT jbyteArray JNICALL
Java_com_llm_chat_Bridge_sebagian(JNIEnv* env, jclass) {
  std::string s;
  {
    std::lock_guard<std::mutex> l(m_data);
    s = sebagian_teks;
  }
  return ke_bytes(env, s);
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_llm_chat_Bridge_load(JNIEnv* env, jclass, jstring path) {
  set_pesan("");
  // lepas model lama dulu supaya RAM tidak menumpuk
  if (ctx) { llama_free(ctx); ctx = nullptr; }
  if (model) { llama_model_free(model); model = nullptr; }

  const char* p = env->GetStringUTFChars(path, 0);
  if (!backend_siap) { llama_backend_init(); backend_siap = true; }
  llama_model_params mp = llama_model_default_params();
  mp.use_mmap = true;
  model = llama_model_load_from_file(p, mp);
  env->ReleaseStringUTFChars(path, p);
  if (!model) {
    set_pesan("Model gagal dibuka (file rusak, bukan GGUF, atau RAM kurang)");
    return JNI_FALSE;
  }

  // coba ukuran konteks normal; kalau gagal, otomatis dikecilkan
  int ladder_ctx[3] = { g_ctx, 1024, 512 };
  int ladder_ub[3] = { g_ubatch, 64, 32 };
  for (int i = 0; i < 3 && !ctx; i++) {
    if (i > 0 && ladder_ctx[i] >= ladder_ctx[i - 1] && ladder_ub[i] >= ladder_ub[i - 1]) continue;
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = ladder_ctx[i];
    cp.n_batch = std::min(N_BATCH, ladder_ctx[i]);
    cp.n_ubatch = std::min(ladder_ub[i], (int) cp.n_batch);
    cp.n_threads = g_threads;
    cp.n_threads_batch = g_threads;
    ctx = llama_init_from_model(model, cp);
    if (ctx) {
      ctx_aktif = ladder_ctx[i];
      batch_aktif = (int) cp.n_batch;
      if (i > 0) {
        set_pesan("konteks dikecilkan ke " + std::to_string(ladder_ctx[i]) + " supaya muat di RAM");
      }
    }
  }
  if (!ctx) {
    llama_model_free(model);
    model = nullptr;
    set_pesan("Konteks gagal dibuat (RAM kurang, tutup aplikasi lain)");
    return JNI_FALSE;
  }
  return JNI_TRUE;
}

extern "C" JNIEXPORT jbyteArray JNICALL
Java_com_llm_chat_Bridge_generate(JNIEnv* env, jclass, jstring prompt) {
  std::string out;
  bool kosong = false;
  if (!sibuk.compare_exchange_strong(kosong, true)) {
    out = "Masih memproses pertanyaan sebelumnya";
    return ke_bytes(env, out);
  }
  berhenti = false;
  set_sebagian("");

  if (!ctx || !model) {
    out = "Model belum dimuat";
  } else {
    const char* c = env->GetStringUTFChars(prompt, 0);
    // Qwen2.5-Coder: tanpa blok <think> (itu khusus Qwen3)
    std::string text = std::string("<|im_start|>user\n") + c +
        "<|im_end|>\n<|im_start|>assistant\n";
    env->ReleaseStringUTFChars(prompt, c);

    const llama_vocab* vocab = llama_model_get_vocab(model);
    llama_memory_clear(llama_get_memory(ctx), true);

    int n = -llama_tokenize(vocab, text.c_str(), text.size(), nullptr, 0, true, true);
    if (n <= 0) {
      out = "Gagal membaca pertanyaan";
    } else if (n > ctx_aktif - 32) {
      out = "Pertanyaan atau file terlalu panjang untuk model ini. Potong dulu jadi lebih pendek.";
    } else {
      std::vector<llama_token> toks(n);
      llama_tokenize(vocab, text.c_str(), text.size(), toks.data(), n, true, true);

      // proses prompt per potongan supaya prompt panjang tidak gagal
      bool gagal = false;
      int pos = 0;
      while (pos < n) {
        if (berhenti) break;
        int len = std::min(batch_aktif, n - pos);
        llama_batch pb = llama_batch_get_one(toks.data() + pos, len);
        if (llama_decode(ctx, pb) != 0) { gagal = true; break; }
        pos += len;
      }

      if (gagal) {
        out = "Gagal memproses pertanyaan (memori tidak cukup?)";
      } else if (!berhenti) {
        llama_sampler* s = llama_sampler_chain_init(llama_sampler_chain_default_params());
        llama_sampler_chain_add(s, llama_sampler_init_top_k(40));
        llama_sampler_chain_add(s, llama_sampler_init_top_p(0.9f, 1));
        llama_sampler_chain_add(s, llama_sampler_init_temp(g_temp));
        llama_sampler_chain_add(s, llama_sampler_init_dist(LLAMA_DEFAULT_SEED));

        int batas = std::min(g_maks, ctx_aktif - n - 1);
        for (int i = 0; i < batas; i++) {
          if (berhenti) break;
          llama_token t = llama_sampler_sample(s, ctx, -1);
          if (llama_vocab_is_eog(vocab, t)) break;
          char buf[256];
          int l = llama_token_to_piece(vocab, t, buf, sizeof(buf), 0, true);
          if (l > 0) {
            out.append(buf, l);
            set_sebagian(out);
          }
          llama_batch b = llama_batch_get_one(&t, 1);
          if (llama_decode(ctx, b) != 0) break;
        }
        llama_sampler_free(s);
      }
    }
  }
  sibuk = false;
  return ke_bytes(env, out);
}
