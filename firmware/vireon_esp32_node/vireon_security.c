/*
 * Vireon ESP32 Edge Security & Authenticated Telemetry Implementation (C99).
 * Zero heap allocation, zero plaintext secret keys in firmware binary.
 */
#include "vireon_security.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

#ifdef ESP_PLATFORM
#include "sdkconfig.h"
#include "esp_err.h"
#include "esp_idf_version.h"
#if defined(CONFIG_MBEDTLS_PSA_CRYPTO_C)
#include "psa/crypto.h"
#endif
#if CONFIG_SOC_HMAC_SUPPORTED
#include "esp_hmac.h"
#else
#include "esp_efuse.h"
#endif
#endif

static const uint32_t VW_SEC_K256[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
    0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
    0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
    0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
    0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
    0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
    0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
    0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
    0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
};

#define VW_SEC_ROTR(x, n) (((x) >> (n)) | ((x) << (32u - (n))))

typedef struct {
    uint32_t state[8];
    uint64_t bitcount;
    uint8_t buffer[64];
    size_t buffer_len;
} VwSha256Ctx;

void vw_secure_zero(void *ptr, size_t len) {
    if (ptr == NULL || len == 0u) return;
    volatile uint8_t *p = (volatile uint8_t *)ptr;
    while (len--) {
        *p++ = 0u;
    }
}

int vw_ct_memcmp(const void *a, const void *b, size_t len) {
    if (a == NULL || b == NULL) return -1;
    const volatile uint8_t *pa = (const volatile uint8_t *)a;
    const volatile uint8_t *pb = (const volatile uint8_t *)b;
    volatile uint8_t diff = 0u;
    for (size_t i = 0u; i < len; ++i) {
        diff = (uint8_t)(diff | (uint8_t)(pa[i] ^ pb[i]));
    }
    return (int)diff;
}

static void vw_sha256_transform(uint32_t state[8], const uint8_t block[64]) {
    uint32_t w[64];
    for (size_t i = 0u; i < 16u; ++i) {
        w[i] = ((uint32_t)block[i * 4u] << 24) |
               ((uint32_t)block[i * 4u + 1u] << 16) |
               ((uint32_t)block[i * 4u + 2u] << 8) |
               ((uint32_t)block[i * 4u + 3u]);
    }
    for (size_t i = 16u; i < 64u; ++i) {
        uint32_t s0 = VW_SEC_ROTR(w[i - 15u], 7u) ^ VW_SEC_ROTR(w[i - 15u], 18u) ^ (w[i - 15u] >> 3u);
        uint32_t s1 = VW_SEC_ROTR(w[i - 2u], 17u) ^ VW_SEC_ROTR(w[i - 2u], 19u) ^ (w[i - 2u] >> 10u);
        w[i] = w[i - 16u] + s0 + w[i - 7u] + s1;
    }

    uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
    uint32_t e = state[4], f = state[5], g = state[6], h = state[7];

    for (size_t i = 0u; i < 64u; ++i) {
        uint32_t S1 = VW_SEC_ROTR(e, 6u) ^ VW_SEC_ROTR(e, 11u) ^ VW_SEC_ROTR(e, 25u);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t temp1 = h + S1 + ch + VW_SEC_K256[i] + w[i];
        uint32_t S0 = VW_SEC_ROTR(a, 2u) ^ VW_SEC_ROTR(a, 13u) ^ VW_SEC_ROTR(a, 22u);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t temp2 = S0 + maj;

        h = g;
        g = f;
        f = e;
        e = d + temp1;
        d = c;
        c = b;
        b = a;
        a = temp1 + temp2;
    }

    state[0] += a;
    state[1] += b;
    state[2] += c;
    state[3] += d;
    state[4] += e;
    state[5] += f;
    state[6] += g;
    state[7] += h;
    vw_secure_zero(w, sizeof(w));
}

static void vw_sha256_init(VwSha256Ctx *ctx) {
    ctx->state[0] = 0x6a09e667u;
    ctx->state[1] = 0xbb67ae85u;
    ctx->state[2] = 0x3c6ef372u;
    ctx->state[3] = 0xa54ff53au;
    ctx->state[4] = 0x510e527fu;
    ctx->state[5] = 0x9b05688cu;
    ctx->state[6] = 0x1f83d9abu;
    ctx->state[7] = 0x5be0cd19u;
    ctx->bitcount = 0u;
    ctx->buffer_len = 0u;
}

static void vw_sha256_update(VwSha256Ctx *ctx, const uint8_t *data, size_t len) {
    if (data == NULL || len == 0u) return;
    ctx->bitcount += (uint64_t)len * 8u;
    size_t offset = 0u;

    if (ctx->buffer_len > 0u) {
        size_t need = 64u - ctx->buffer_len;
        if (len < need) {
            memcpy(&ctx->buffer[ctx->buffer_len], data, len);
            ctx->buffer_len += len;
            return;
        }
        memcpy(&ctx->buffer[ctx->buffer_len], data, need);
        vw_sha256_transform(ctx->state, ctx->buffer);
        ctx->buffer_len = 0u;
        offset = need;
    }

    while (offset + 64u <= len) {
        vw_sha256_transform(ctx->state, &data[offset]);
        offset += 64u;
    }

    if (offset < len) {
        ctx->buffer_len = len - offset;
        memcpy(ctx->buffer, &data[offset], ctx->buffer_len);
    }
}

static void vw_sha256_final(VwSha256Ctx *ctx, uint8_t out_hash[VW_SHA256_DIGEST_SIZE]) {
    ctx->buffer[ctx->buffer_len++] = 0x80u;
    if (ctx->buffer_len > 56u) {
        while (ctx->buffer_len < 64u) {
            ctx->buffer[ctx->buffer_len++] = 0x00u;
        }
        vw_sha256_transform(ctx->state, ctx->buffer);
        ctx->buffer_len = 0u;
    }
    while (ctx->buffer_len < 56u) {
        ctx->buffer[ctx->buffer_len++] = 0x00u;
    }
    for (int i = 0; i < 8; ++i) {
        ctx->buffer[56 + i] = (uint8_t)((ctx->bitcount >> (56 - i * 8)) & 0xFFu);
    }
    vw_sha256_transform(ctx->state, ctx->buffer);

    for (size_t i = 0u; i < 8u; ++i) {
        out_hash[i * 4u]      = (uint8_t)(ctx->state[i] >> 24);
        out_hash[i * 4u + 1u] = (uint8_t)(ctx->state[i] >> 16);
        out_hash[i * 4u + 2u] = (uint8_t)(ctx->state[i] >> 8);
        out_hash[i * 4u + 3u] = (uint8_t)(ctx->state[i]);
    }
    vw_secure_zero(ctx, sizeof(*ctx));
}

void vw_sha256(const uint8_t *data, size_t len, uint8_t out_hash[VW_SHA256_DIGEST_SIZE]) {
    VwSha256Ctx ctx;
    vw_sha256_init(&ctx);
    vw_sha256_update(&ctx, data, len);
    vw_sha256_final(&ctx, out_hash);
}

void vw_hmac_sha256(
    const uint8_t *key,
    size_t key_len,
    const uint8_t *msg,
    size_t msg_len,
    uint8_t out_mac[VW_SHA256_DIGEST_SIZE]
) {
    uint8_t k_block[64];
    uint8_t k_ipad[64];
    uint8_t k_opad[64];
    uint8_t inner_hash[VW_SHA256_DIGEST_SIZE];
    VwSha256Ctx ctx;

    memset(k_block, 0, sizeof(k_block));
    if (key != NULL && key_len > 0u) {
        if (key_len > 64u) {
            vw_sha256(key, key_len, k_block);
        } else {
            memcpy(k_block, key, key_len);
        }
    }

    for (size_t i = 0u; i < 64u; ++i) {
        k_ipad[i] = (uint8_t)(k_block[i] ^ 0x36u);
        k_opad[i] = (uint8_t)(k_block[i] ^ 0x5cu);
    }

    vw_sha256_init(&ctx);
    vw_sha256_update(&ctx, k_ipad, sizeof(k_ipad));
    if (msg != NULL && msg_len > 0u) {
        vw_sha256_update(&ctx, msg, msg_len);
    }
    vw_sha256_final(&ctx, inner_hash);

    vw_sha256_init(&ctx);
    vw_sha256_update(&ctx, k_opad, sizeof(k_opad));
    vw_sha256_update(&ctx, inner_hash, sizeof(inner_hash));
    vw_sha256_final(&ctx, out_mac);

    vw_secure_zero(k_block, sizeof(k_block));
    vw_secure_zero(k_ipad, sizeof(k_ipad));
    vw_secure_zero(k_opad, sizeof(k_opad));
    vw_secure_zero(inner_hash, sizeof(inner_hash));
}

#ifndef ESP_PLATFORM
static uint8_t g_test_root_key[VW_HMAC_KEY_SIZE];
static uint8_t g_test_root_key_set = 0u;

void vw_security_set_test_root_key(const uint8_t root_key32[VW_HMAC_KEY_SIZE]) {
    if (root_key32 == NULL) {
        vw_secure_zero(g_test_root_key, sizeof(g_test_root_key));
        g_test_root_key_set = 0u;
    } else {
        memcpy(g_test_root_key, root_key32, VW_HMAC_KEY_SIZE);
        g_test_root_key_set = 1u;
    }
}
#endif

int vw_derive_key_from_efuse(
    const uint8_t *domain_label,
    size_t domain_len,
    uint8_t out_key32[VW_HMAC_KEY_SIZE]
) {
    if (domain_label == NULL || domain_len == 0u || out_key32 == NULL) {
        return -1;
    }

#ifdef ESP_PLATFORM

#if defined(PSA_KEY_LIFETIME_ESP_HMAC) && defined(CONFIG_MBEDTLS_PSA_CRYPTO_C)
    /* ESP-IDF PSA Crypto opaque eFuse HMAC key path (ESP32-S3/C3/C6/S2) */
    if (psa_crypto_init() != PSA_SUCCESS) {
        return -1;
    }
    psa_key_attributes_t attributes = PSA_KEY_ATTRIBUTES_INIT;
    psa_set_key_lifetime(&attributes, PSA_KEY_LIFETIME_ESP_HMAC);
    psa_set_key_usage_flags(&attributes, PSA_KEY_USAGE_SIGN_MESSAGE);
    psa_set_key_algorithm(&attributes, PSA_ALG_HMAC(PSA_ALG_SHA_256));
    psa_set_key_type(&attributes, PSA_KEY_TYPE_HMAC);
    psa_set_key_bits(&attributes, 256);

    esp_hmac_opaque_key_t opaque_key = {
        .efuse_key_id = HMAC_KEY4,
    };
    psa_key_id_t key_id = 0;
    psa_status_t st = psa_import_key(
        &attributes,
        (const uint8_t *)&opaque_key,
        sizeof(opaque_key),
        &key_id
    );
    psa_reset_key_attributes(&attributes);
    if (st != PSA_SUCCESS) {
        return -1;
    }

    size_t mac_len = 0u;
    st = psa_mac_compute(
        key_id,
        PSA_ALG_HMAC(PSA_ALG_SHA_256),
        domain_label,
        domain_len,
        out_key32,
        VW_HMAC_KEY_SIZE,
        &mac_len
    );
    psa_destroy_key(key_id);
    return (st == PSA_SUCCESS && mac_len == VW_HMAC_KEY_SIZE) ? 0 : -1;

#elif CONFIG_SOC_HMAC_SUPPORTED
    /* ESP-IDF v5.x hardware eFuse HMAC peripheral (`esp_hmac_calculate` in upstream mode) */
    uint8_t hw_mac[VW_HMAC_KEY_SIZE];
    esp_err_t err = esp_hmac_calculate(HMAC_KEY4, domain_label, domain_len, hw_mac);
    if (err != ESP_OK) {
        vw_secure_zero(hw_mac, sizeof(hw_mac));
        return -1;
    }
    memcpy(out_key32, hw_mac, VW_HMAC_KEY_SIZE);
    vw_secure_zero(hw_mac, sizeof(hw_mac));
    return 0;

#else
    /* Fallback for classic ESP32 without hardware HMAC peripheral: eFuse BLK3 + PSA/SW HMAC */
    uint8_t root_key[VW_HMAC_KEY_SIZE];
    if (esp_efuse_read_block(EFUSE_BLK3, root_key, 0u, 256u) != ESP_OK) {
        vw_secure_zero(root_key, sizeof(root_key));
        return -1;
    }
#if defined(CONFIG_MBEDTLS_PSA_CRYPTO_C)
    if (psa_crypto_init() != PSA_SUCCESS) {
        vw_secure_zero(root_key, sizeof(root_key));
        return -1;
    }
    psa_key_attributes_t attributes = PSA_KEY_ATTRIBUTES_INIT;
    psa_set_key_usage_flags(&attributes, PSA_KEY_USAGE_SIGN_MESSAGE);
    psa_set_key_algorithm(&attributes, PSA_ALG_HMAC(PSA_ALG_SHA_256));
    psa_set_key_type(&attributes, PSA_KEY_TYPE_HMAC);
    psa_set_key_bits(&attributes, 256);

    psa_key_id_t key_id = 0;
    psa_status_t st = psa_import_key(&attributes, root_key, sizeof(root_key), &key_id);
    vw_secure_zero(root_key, sizeof(root_key));
    psa_reset_key_attributes(&attributes);
    if (st != PSA_SUCCESS) {
        return -1;
    }

    size_t mac_len = 0u;
    st = psa_mac_compute(
        key_id,
        PSA_ALG_HMAC(PSA_ALG_SHA_256),
        domain_label,
        domain_len,
        out_key32,
        VW_HMAC_KEY_SIZE,
        &mac_len
    );
    psa_destroy_key(key_id);
    return (st == PSA_SUCCESS && mac_len == VW_HMAC_KEY_SIZE) ? 0 : -1;
#else
    vw_hmac_sha256(root_key, VW_HMAC_KEY_SIZE, domain_label, domain_len, out_key32);
    vw_secure_zero(root_key, sizeof(root_key));
    return 0;
#endif
#endif

#else
    /* Host GCC unit-test path: requires explicit call to `vw_security_set_test_root_key()` */
    if (g_test_root_key_set == 0u) {
        return -1;
    }
    vw_hmac_sha256(g_test_root_key, VW_HMAC_KEY_SIZE, domain_label, domain_len, out_key32);
    return 0;
#endif
}

int vw_derive_model_key(uint8_t out_key32[VW_HMAC_KEY_SIZE]) {
    const char *domain = VW_MODEL_KEY_DOMAIN;
    return vw_derive_key_from_efuse((const uint8_t *)domain, strlen(domain), out_key32);
}

int vw_derive_telemetry_key(uint8_t out_key32[VW_HMAC_KEY_SIZE]) {
    const char *domain = VW_TELEMETRY_KEY_DOMAIN;
    return vw_derive_key_from_efuse((const uint8_t *)domain, strlen(domain), out_key32);
}

static int vw_validate_device_id(const char *device_id) {
    if (device_id == NULL || device_id[0] == '\0') {
        return -1;
    }
    size_t len = 0u;
    for (const unsigned char *p = (const unsigned char *)device_id; *p != '\0'; ++p) {
        if (*p < 0x20u || *p == '|' || *p == '"' || *p == '\\') {
            return -1;
        }
        ++len;
        if (len > 64u) {
            return -1;
        }
    }
    return 0;
}

static double vw_sanitize_zero_d(float val) {
    double d = isfinite(val) ? (double)val : 0.0;
    return (d == 0.0) ? 0.0 : d;
}

int vw_format_canonical_string(
    const char *device_id,
    uint64_t seq,
    const VwPrediction *pred,
    char *out_buf,
    size_t out_cap
) {
    if (vw_validate_device_id(device_id) != 0 || pred == NULL || out_buf == NULL || out_cap == 0u) {
        return -1;
    }

    double hi = vw_sanitize_zero_d(pred->health_index);
    double rul = vw_sanitize_zero_d(pred->predicted_rul_s);

    int n = snprintf(
        out_buf,
        out_cap,
        "%s|%llu|%u|%.4f|%.2f",
        device_id,
        (unsigned long long)seq,
        (unsigned int)pred->fault_code,
        hi,
        rul
    );
    if (n < 0 || (size_t)n >= out_cap) {
        return -1;
    }
    return n;
}

int vw_build_signed_packet(
    const char *device_id,
    uint64_t seq,
    const VwPrediction *pred,
    const uint8_t hmac_key[VW_HMAC_KEY_SIZE],
    char *out_json,
    size_t out_cap
) {
    if (pred == NULL || hmac_key == NULL || out_json == NULL || out_cap == 0u) {
        return -1;
    }

    char canonical[192];
    int canon_len = vw_format_canonical_string(device_id, seq, pred, canonical, sizeof(canonical));
    if (canon_len <= 0) {
        return -1;
    }

    uint8_t mac[VW_SHA256_DIGEST_SIZE];
#if defined(ESP_PLATFORM) && defined(CONFIG_MBEDTLS_PSA_CRYPTO_C)
    if (psa_crypto_init() == PSA_SUCCESS) {
        psa_key_attributes_t attr = PSA_KEY_ATTRIBUTES_INIT;
        psa_set_key_usage_flags(&attr, PSA_KEY_USAGE_SIGN_MESSAGE);
        psa_set_key_algorithm(&attr, PSA_ALG_HMAC(PSA_ALG_SHA_256));
        psa_set_key_type(&attr, PSA_KEY_TYPE_HMAC);
        psa_set_key_bits(&attr, 256);
        psa_key_id_t kid = 0;
        size_t mac_len = 0u;
        if (psa_import_key(&attr, hmac_key, VW_HMAC_KEY_SIZE, &kid) == PSA_SUCCESS) {
            psa_status_t st = psa_mac_compute(
                kid,
                PSA_ALG_HMAC(PSA_ALG_SHA_256),
                (const uint8_t *)canonical,
                (size_t)canon_len,
                mac,
                sizeof(mac),
                &mac_len
            );
            psa_destroy_key(kid);
            psa_reset_key_attributes(&attr);
            if (st != PSA_SUCCESS || mac_len != VW_SHA256_DIGEST_SIZE) {
                vw_hmac_sha256(
                    hmac_key,
                    VW_HMAC_KEY_SIZE,
                    (const uint8_t *)canonical,
                    (size_t)canon_len,
                    mac
                );
            }
        } else {
            psa_reset_key_attributes(&attr);
            vw_hmac_sha256(
                hmac_key,
                VW_HMAC_KEY_SIZE,
                (const uint8_t *)canonical,
                (size_t)canon_len,
                mac
            );
        }
    } else {
        vw_hmac_sha256(
            hmac_key,
            VW_HMAC_KEY_SIZE,
            (const uint8_t *)canonical,
            (size_t)canon_len,
            mac
        );
    }
#else
    vw_hmac_sha256(
        hmac_key,
        VW_HMAC_KEY_SIZE,
        (const uint8_t *)canonical,
        (size_t)canon_len,
        mac
    );
#endif

    static const char HEX_DIGITS[] = "0123456789abcdef";
    char hmac_hex[VW_HMAC_HEX_LEN + 1u];
    for (size_t i = 0u; i < VW_SHA256_DIGEST_SIZE; ++i) {
        hmac_hex[i * 2u]      = HEX_DIGITS[(mac[i] >> 4) & 0x0Fu];
        hmac_hex[i * 2u + 1u] = HEX_DIGITS[mac[i] & 0x0Fu];
    }
    hmac_hex[VW_HMAC_HEX_LEN] = '\0';

    double conf = vw_sanitize_zero_d(pred->confidence);
    double hi   = vw_sanitize_zero_d(pred->health_index);
    double rul  = vw_sanitize_zero_d(pred->predicted_rul_s);

    int written = snprintf(
        out_json,
        out_cap,
        "{\"device_id\":\"%s\",\"seq\":%llu,\"fault_code\":%u,"
        "\"confidence\":%.4f,\"health_index\":%.4f,\"predicted_rul_s\":%.2f,"
        "\"hmac\":\"%s\"}",
        device_id,
        (unsigned long long)seq,
        (unsigned int)pred->fault_code,
        conf,
        hi,
        rul,
        hmac_hex
    );

    vw_secure_zero(canonical, sizeof(canonical));
    vw_secure_zero(mac, sizeof(mac));
    vw_secure_zero(hmac_hex, sizeof(hmac_hex));

    if (written < 0 || (size_t)written >= out_cap) {
        return -1;
    }
    return written;
}
