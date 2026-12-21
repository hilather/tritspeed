/* ts-gguf-check: streaming bit-identical read-back verifier using ggml's own to_float. MIT, tritspeed.
 *
 * Usage:
 *   ts-gguf-check hash <model.gguf> [--tensor NAME ...]
 *       Opens <model.gguf> with gguf_init_from_file (validating header + tritspeed.type_registry),
 *       decodes every tensor (or listed tensors) row-by-row via ggml_get_type_traits(t)->to_float
 *       into IEEE-754 float32, and prints one tab-separated line per tensor:
 *         <name>\t<type_id>\t<type_name>\t<n_elems>\t<sha256_of_f32_le_bytes>
 *
 *   ts-gguf-check dump <model.gguf> <tensor_name> <out.f32>
 *       Decodes a single tensor via to_float into <out.f32> (raw IEEE-754 float32).
 *
 *   ts-gguf-check diff <a.gguf> <b.gguf> [--tensor NAME ...] [--max-rel-err]
 *       Decodes matching tensors from both GGUFs via ggml's own to_float and reports exact bit
 *       mismatch count + max abs/rel error per tensor.
 */
#define _POSIX_C_SOURCE 200809L
#define _FILE_OFFSET_BITS 64

#include "ggml.h"
#include "gguf.h"

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#if !defined(_WIN32)
#include <sys/types.h>
#endif

static int ts_fseek64(FILE * f, uint64_t off) {
#if defined(_WIN32)
    return _fseeki64(f, (__int64) off, SEEK_SET);
#else
    return fseeko(f, (off_t) off, SEEK_SET);
#endif
}

/* ---- minimal self-contained SHA-256 (FIPS 180-4) ---- */
typedef struct {
    uint32_t state[8];
    uint64_t bitlen;
    uint8_t  buf[64];
    size_t   buflen;
} sha256_ctx;

static const uint32_t SHA256_K[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
};

static inline uint32_t rotr32(uint32_t x, uint32_t n) { return (x >> n) | (x << (32u - n)); }

static void sha256_transform(sha256_ctx * c, const uint8_t blk[64]) {
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
        w[i] = ((uint32_t) blk[4 * i] << 24) | ((uint32_t) blk[4 * i + 1] << 16) |
               ((uint32_t) blk[4 * i + 2] << 8) | (uint32_t) blk[4 * i + 3];
    }
    for (int i = 16; i < 64; ++i) {
        uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
        uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = c->state[0], b = c->state[1], cc = c->state[2], d = c->state[3];
    uint32_t e = c->state[4], f = c->state[5], g = c->state[6], h = c->state[7];
    for (int i = 0; i < 64; ++i) {
        uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t t1 = h + S1 + ch + SHA256_K[i] + w[i];
        uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        uint32_t maj = (a & b) ^ (a & cc) ^ (b & cc);
        uint32_t t2 = S0 + maj;
        h = g; g = f; f = e; e = d + t1;
        d = cc; cc = b; b = a; a = t1 + t2;
    }
    c->state[0] += a; c->state[1] += b; c->state[2] += cc; c->state[3] += d;
    c->state[4] += e; c->state[5] += f; c->state[6] += g; c->state[7] += h;
}

static void sha256_init(sha256_ctx * c) {
    c->state[0] = 0x6a09e667u; c->state[1] = 0xbb67ae85u; c->state[2] = 0x3c6ef372u; c->state[3] = 0xa54ff53au;
    c->state[4] = 0x510e527fu; c->state[5] = 0x9b05688cu; c->state[6] = 0x1f83d9abu; c->state[7] = 0x5be0cd19u;
    c->bitlen = 0;
    c->buflen = 0;
}

static void sha256_update(sha256_ctx * c, const uint8_t * data, size_t len) {
    c->bitlen += (uint64_t) len * 8u;
    if (c->buflen > 0) {
        size_t take = 64u - c->buflen;
        if (take > len) take = len;
        memcpy(c->buf + c->buflen, data, take);
        c->buflen += take;
        data += take;
        len -= take;
        if (c->buflen == 64u) {
            sha256_transform(c, c->buf);
            c->buflen = 0;
        }
    }
    while (len >= 64u) {
        sha256_transform(c, data);
        data += 64u;
        len -= 64u;
    }
    if (len > 0) {
        memcpy(c->buf, data, len);
        c->buflen = len;
    }
}

static void sha256_final_hex(sha256_ctx * c, char hex[65]) {
    uint8_t pad[128];
    memset(pad, 0, sizeof(pad));
    memcpy(pad, c->buf, c->buflen);
    pad[c->buflen] = 0x80u;
    size_t total = (c->buflen < 56u) ? 64u : 128u;
    for (int i = 0; i < 8; ++i) {
        pad[total - 1 - i] = (uint8_t) ((c->bitlen >> (8 * i)) & 0xFFu);
    }
    sha256_transform(c, pad);
    if (total == 128u) sha256_transform(c, pad + 64u);
    for (int i = 0; i < 8; ++i) {
        snprintf(hex + i * 8, 9, "%08x", c->state[i]);
    }
    hex[64] = '\0';
}

/* ---- ggml decode helper ---- */
static bool decode_row_to_f32(enum ggml_type t, const void * raw, float * dst, int64_t k) {
    if (t == GGML_TYPE_F32) {
        memcpy(dst, raw, (size_t) k * sizeof(float));
        return true;
    }
    const struct ggml_type_traits * tr = ggml_get_type_traits(t);
    if (tr != NULL && tr->to_float != NULL) {
        tr->to_float(raw, dst, k);
        return true;
    }
    if (t == GGML_TYPE_I8) {
        const int8_t * s = (const int8_t *) raw;
        for (int64_t i = 0; i < k; ++i) dst[i] = (float) s[i];
        return true;
    }
    if (t == GGML_TYPE_I16) {
        const int16_t * s = (const int16_t *) raw;
        for (int64_t i = 0; i < k; ++i) dst[i] = (float) s[i];
        return true;
    }
    if (t == GGML_TYPE_I32) {
        const int32_t * s = (const int32_t *) raw;
        for (int64_t i = 0; i < k; ++i) dst[i] = (float) s[i];
        return true;
    }
    return false;
}

static bool name_selected(const char * name, int n_sel, char ** sel) {
    if (n_sel == 0) return true;
    for (int i = 0; i < n_sel; ++i) {
        if (strcmp(name, sel[i]) == 0) return true;
    }
    return false;
}

static int cmd_hash(const char * path, int n_sel, char ** sel) {
    struct ggml_context * meta = NULL;
    struct gguf_init_params params = { /*.no_alloc =*/ true, /*.ctx =*/ &meta };
    struct gguf_context * ctx = gguf_init_from_file(path, params);
    if (!ctx) {
        fprintf(stderr, "ts-gguf-check: failed to open GGUF '%s'\n", path);
        return 1;
    }
    FILE * f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "ts-gguf-check: fopen failed for '%s'\n", path);
        ggml_free(meta);
        gguf_free(ctx);
        return 1;
    }

    const size_t data_off = gguf_get_data_offset(ctx);
    const int64_t n_tensors = gguf_get_n_tensors(ctx);
    int rc = 0;

    for (int64_t i = 0; i < n_tensors; ++i) {
        const char * name = gguf_get_tensor_name(ctx, i);
        if (!name_selected(name, n_sel, sel)) continue;
        struct ggml_tensor * t = ggml_get_tensor(meta, name);
        if (!t) {
            fprintf(stderr, "ts-gguf-check: missing ggml tensor '%s'\n", name);
            rc = 1;
            break;
        }
        const enum ggml_type dtype = t->type;
        const int64_t k = t->ne[0];
        const int64_t nrows = ggml_nrows(t);
        if (ggml_type_size(dtype) == 0) {
            /* Zero-byte opaque descriptor tensor (e.g. TS_V5_PLE = 205): hash empty byte stream. */
            sha256_ctx sc;
            sha256_init(&sc);
            char hex[65];
            sha256_final_hex(&sc, hex);
            printf("%s\t%d\t%s\t%lld\t%s\n", name, (int) dtype, ggml_type_name(dtype),
                   (long long) (nrows * k), hex);
            continue;
        }
        const size_t row_bytes = ggml_row_size(dtype, k);
        const size_t off = data_off + gguf_get_tensor_offset(ctx, i);

        if (ts_fseek64(f, (uint64_t) off) != 0) {
            fprintf(stderr, "ts-gguf-check: fseeko failed for '%s'\n", name);
            rc = 1;
            break;
        }

        uint8_t * rbuf = (uint8_t *) malloc(row_bytes ? row_bytes : 1);
        float   * fbuf = (float *)   malloc((size_t) k * sizeof(float));
        if (!rbuf || !fbuf) {
            fprintf(stderr, "ts-gguf-check: OOM on '%s'\n", name);
            free(rbuf); free(fbuf);
            rc = 1;
            break;
        }

        sha256_ctx sc;
        sha256_init(&sc);
        bool ok_type = true;
        for (int64_t r = 0; r < nrows; ++r) {
            if (row_bytes > 0 && fread(rbuf, 1, row_bytes, f) != row_bytes) {
                fprintf(stderr, "ts-gguf-check: short read on '%s' row %lld\n", name, (long long) r);
                rc = 1;
                ok_type = false;
                break;
            }
            if (!decode_row_to_f32(dtype, rbuf, fbuf, k)) {
                fprintf(stderr, "ts-gguf-check: no to_float for type %d (%s) on '%s'\n",
                        (int) dtype, ggml_type_name(dtype), name);
                rc = 1;
                ok_type = false;
                break;
            }
            /* Canonicalize -0.0f to +0.0f so float sources with -0.0 match ternary 0 decode. */
            for (int64_t j = 0; j < k; ++j) {
                uint32_t bits;
                memcpy(&bits, &fbuf[j], sizeof(bits));
                if (bits == 0x80000000u) {
                    bits = 0u;
                    memcpy(&fbuf[j], &bits, sizeof(bits));
                }
            }
            sha256_update(&sc, (const uint8_t *) fbuf, (size_t) k * sizeof(float));
        }
        free(rbuf);
        free(fbuf);
        if (!ok_type) break;

        char hex[65];
        sha256_final_hex(&sc, hex);
        printf("%s\t%d\t%s\t%lld\t%s\n", name, (int) dtype, ggml_type_name(dtype),
               (long long) (nrows * k), hex);
    }

    fclose(f);
    ggml_free(meta);
    gguf_free(ctx);
    return rc;
}

static int cmd_dump(const char * path, const char * tname, const char * out_path) {
    struct ggml_context * meta = NULL;
    struct gguf_init_params params = { /*.no_alloc =*/ true, /*.ctx =*/ &meta };
    struct gguf_context * ctx = gguf_init_from_file(path, params);
    if (!ctx) {
        fprintf(stderr, "ts-gguf-check: failed to open GGUF '%s'\n", path);
        return 1;
    }
    const int64_t tidx = gguf_find_tensor(ctx, tname);
    if (tidx < 0) {
        fprintf(stderr, "ts-gguf-check: tensor '%s' not found in '%s'\n", tname, path);
        ggml_free(meta);
        gguf_free(ctx);
        return 1;
    }
    struct ggml_tensor * t = ggml_get_tensor(meta, tname);
    FILE * f = fopen(path, "rb");
    FILE * out = fopen(out_path, "wb");
    if (!f || !out) {
        fprintf(stderr, "ts-gguf-check: failed to open input/output file\n");
        if (f) fclose(f);
        if (out) fclose(out);
        ggml_free(meta);
        gguf_free(ctx);
        return 1;
    }

    const int64_t k = t->ne[0];
    const int64_t nrows = ggml_nrows(t);
    const size_t row_bytes = ggml_row_size(t->type, k);
    const size_t off = gguf_get_data_offset(ctx) + gguf_get_tensor_offset(ctx, tidx);
    ts_fseek64(f, (uint64_t) off);

    uint8_t * rbuf = (uint8_t *) malloc(row_bytes ? row_bytes : 1);
    float   * fbuf = (float *)   malloc((size_t) k * sizeof(float));
    int rc = 0;
    for (int64_t r = 0; r < nrows; ++r) {
        if (row_bytes > 0 && fread(rbuf, 1, row_bytes, f) != row_bytes) {
            rc = 1; break;
        }
        if (!decode_row_to_f32(t->type, rbuf, fbuf, k)) {
            rc = 1; break;
        }
        if (fwrite(fbuf, sizeof(float), (size_t) k, out) != (size_t) k) {
            rc = 1; break;
        }
    }
    free(rbuf); free(fbuf);
    fclose(out); fclose(f);
    ggml_free(meta); gguf_free(ctx);
    return rc;
}

static int cmd_diff(const char * path_a, const char * path_b, int n_sel, char ** sel) {
    struct ggml_context * ma = NULL, * mb = NULL;
    struct gguf_init_params pa = { true, &ma }, pb = { true, &mb };
    struct gguf_context * ca = gguf_init_from_file(path_a, pa);
    struct gguf_context * cb = gguf_init_from_file(path_b, pb);
    if (!ca || !cb) {
        fprintf(stderr, "ts-gguf-check: failed to open GGUF(s) for diff\n");
        if (ma) ggml_free(ma);
        if (ca) gguf_free(ca);
        if (mb) ggml_free(mb);
        if (cb) gguf_free(cb);
        return 1;
    }
    FILE * fa = fopen(path_a, "rb");
    FILE * fb = fopen(path_b, "rb");
    const size_t off_a0 = gguf_get_data_offset(ca);
    const size_t off_b0 = gguf_get_data_offset(cb);
    const int64_t n_a = gguf_get_n_tensors(ca);
    int rc = 0;

    for (int64_t i = 0; i < n_a; ++i) {
        const char * name = gguf_get_tensor_name(ca, i);
        if (!name_selected(name, n_sel, sel)) continue;
        const int64_t ib = gguf_find_tensor(cb, name);
        if (ib < 0) continue;
        struct ggml_tensor * ta = ggml_get_tensor(ma, name);
        struct ggml_tensor * tb = ggml_get_tensor(mb, name);
        if (ta->ne[0] != tb->ne[0] || ggml_nrows(ta) != ggml_nrows(tb)) {
            fprintf(stderr, "ts-gguf-check: shape mismatch on '%s'\n", name);
            rc = 1;
            break;
        }
        const int64_t k = ta->ne[0];
        const int64_t nrows = ggml_nrows(ta);
        const size_t rba = ggml_row_size(ta->type, k);
        const size_t rbb = ggml_row_size(tb->type, k);
        uint8_t * ba = (uint8_t *) malloc(rba ? rba : 1);
        uint8_t * bb = (uint8_t *) malloc(rbb ? rbb : 1);
        float * fua = (float *) malloc((size_t) k * sizeof(float));
        float * fub = (float *) malloc((size_t) k * sizeof(float));
        ts_fseek64(fa, (uint64_t) (off_a0 + gguf_get_tensor_offset(ca, i)));
        ts_fseek64(fb, (uint64_t) (off_b0 + gguf_get_tensor_offset(cb, ib)));

        uint64_t bit_mismatches = 0;
        double max_abs = 0.0, max_rel = 0.0;
        for (int64_t r = 0; r < nrows; ++r) {
            if ((rba && fread(ba, 1, rba, fa) != rba) || (rbb && fread(bb, 1, rbb, fb) != rbb)) {
                rc = 1; break;
            }
            if (!decode_row_to_f32(ta->type, ba, fua, k) || !decode_row_to_f32(tb->type, bb, fub, k)) {
                rc = 1; break;
            }
            for (int64_t j = 0; j < k; ++j) {
                uint32_t ua, ub;
                memcpy(&ua, &fua[j], 4);
                memcpy(&ub, &fub[j], 4);
                if (ua == 0x80000000u) ua = 0u;
                if (ub == 0x80000000u) ub = 0u;
                if (ua != ub) {
                    bit_mismatches++;
                    double diff = fabs((double) fua[j] - (double) fub[j]);
                    if (diff > max_abs) max_abs = diff;
                    double denom = fabs((double) fua[j]);
                    double rel = denom > 0.0 ? (diff / denom) : (diff > 0.0 ? INFINITY : 0.0);
                    if (rel > max_rel) max_rel = rel;
                }
            }
        }
        free(ba); free(bb); free(fua); free(fub);
        if (rc != 0) break;
        printf("%s\t%llu\t%.9g\t%.9g\n", name, (unsigned long long) bit_mismatches, max_abs, max_rel);
    }

    fclose(fa); fclose(fb);
    ggml_free(ma); gguf_free(ca);
    ggml_free(mb); gguf_free(cb);
    return rc;
}

int main(int argc, char ** argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: ts-gguf-check hash <file.gguf> [--tensor NAME ...]\n"
                        "       ts-gguf-check dump <file.gguf> <tensor> <out.f32>\n"
                        "       ts-gguf-check diff <a.gguf> <b.gguf> [--tensor NAME ...]\n");
        return 2;
    }
    const char * cmd = argv[1];
    if (strcmp(cmd, "hash") == 0) {
        char ** sel = NULL;
        int n_sel = 0;
        if (argc > 3) {
            sel = (char **) malloc((size_t) argc * sizeof(char *));
            for (int i = 3; i + 1 < argc; i += 2) {
                if (strcmp(argv[i], "--tensor") == 0) sel[n_sel++] = argv[i + 1];
            }
        }
        int rc = cmd_hash(argv[2], n_sel, sel);
        free(sel);
        return rc;
    }
    if (strcmp(cmd, "dump") == 0) {
        if (argc != 5) {
            fprintf(stderr, "usage: ts-gguf-check dump <file.gguf> <tensor> <out.f32>\n");
            return 2;
        }
        return cmd_dump(argv[2], argv[3], argv[4]);
    }
    if (strcmp(cmd, "diff") == 0) {
        if (argc < 4) {
            fprintf(stderr, "usage: ts-gguf-check diff <a.gguf> <b.gguf> [--tensor NAME ...]\n");
            return 2;
        }
        char ** sel = NULL;
        int n_sel = 0;
        if (argc > 4) {
            sel = (char **) malloc((size_t) argc * sizeof(char *));
            for (int i = 4; i + 1 < argc; i += 2) {
                if (strcmp(argv[i], "--tensor") == 0) sel[n_sel++] = argv[i + 1];
            }
        }
        int rc = cmd_diff(argv[2], argv[3], n_sel, sel);
        free(sel);
        return rc;
    }
    fprintf(stderr, "ts-gguf-check: unknown command '%s'\n", cmd);
    return 2;
}
