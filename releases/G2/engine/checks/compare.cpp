// Compile this probe separately against each tree. Only pass small synthetic GGUFs.
#include <llama.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>

static void require(bool ok) {
    if (!ok) std::abort();
}

int main(int argc, char **argv) {
    if (argc != 3) return 2;
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    if (std::getenv("CHECK_MMAP_LAZY")) {
        mp.load_mode = LLAMA_LOAD_MODE_MMAP;
        mp.lazy_mode = LLAMA_LAZY_MODE_ON;
    }
    auto *model = llama_model_load_from_file(argv[1], mp);
    require(model);
    auto cp = llama_context_default_params();
    cp.n_ctx = 256;
    cp.n_batch = 128;
    cp.n_ubatch = 32;
    cp.n_threads = cp.n_threads_batch = 1;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    auto *ctx = llama_init_from_model(model, cp);
    require(ctx);
    const int nv = llama_vocab_n_tokens(llama_model_get_vocab(model));
    require(nv == 128);
    auto *b = llama_batch_ext_init(ctx);
    require(b);
    FILE *f = std::fopen(argv[2], "wb");
    require(f);
    int pos = 0;
    for (int len : {67, 1, 1, 4, 1, 9, 1, 1, 4, 1, 1, 1, 1, 1, 1, 1}) {
        llama_batch_ext_clear(b);
        for (int i = 0; i < len; ++i) {
            const int idx = llama_batch_ext_add_token(b, 0, (pos * 17 + 9) % nv);
            require(idx == i);
            const llama_pos p = pos++;
            require(llama_batch_ext_set_pos(b, idx, &p));
            require(llama_batch_ext_set_output_logits(b, idx, true));
        }
        require(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b) == 0);
        for (int i = 0; i < len; ++i) {
            const float *values = llama_get_logits_ith(ctx, i);
            require(values);
            for (int j = 0; j < nv; ++j) require(std::isfinite(values[j]));
            require(std::fwrite(values, sizeof(float), nv, f) == (size_t)nv);
        }
    }
    require(std::fclose(f) == 0);
    std::fprintf(stderr, "%d token rows x %d logits\n", pos, nv);
    llama_batch_ext_free(b);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
}
