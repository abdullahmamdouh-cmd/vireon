/*
 * Vireon ESP32 Edge Security & Authenticated Telemetry Module (C99).
 *
 * Provides:
 *   - Pure C99 SHA-256 and RFC-2104 HMAC-SHA256 (`vw_hmac_sha256`).
 *   - Constant-time memory comparison (`vw_ct_memcmp`) and secret wiping (`vw_secure_zero`).
 *   - Hardware-rooted key derivation (`vw_derive_model_key`, `vw_derive_telemetry_key`)
 *     backed by ESP-IDF `psa_mac_compute` / eFuse HMAC peripheral on ESP32 targets,
 *     with an explicit host test hook (`vw_security_set_test_root_key`) for `gcc` unit tests.
 *   - Signed JSON telemetry packet builder (`vw_build_signed_packet`) over the exact
 *     deterministic canonical signing string:
 *       "{device_id}|{seq}|{fault_code}|{health_index:.4f}|{predicted_rul_s:.2f}"
 */
#ifndef VIREON_SECURITY_H
#define VIREON_SECURITY_H

#include <stddef.h>
#include <stdint.h>
#include "vireon_model.h"

#ifdef __cplusplus
extern "C" {
#endif

#define VW_SHA256_DIGEST_SIZE   32u
#define VW_HMAC_KEY_SIZE        32u
#define VW_HMAC_HEX_LEN         64u
#define VW_MODEL_KEY_DOMAIN     "vireon-model-v1"
#define VW_TELEMETRY_KEY_DOMAIN "vireon-telemetry-v1"

/* Zero-wipe sensitive stack or key buffers so compiler dead-store elimination cannot skip it. */
void vw_secure_zero(void *ptr, size_t len);

/* Constant-time byte comparison. Returns 0 if equal, non-zero otherwise. */
int vw_ct_memcmp(const void *a, const void *b, size_t len);

/* Pure C99 streaming-capable single-call SHA-256 digest (zero heap allocation). */
void vw_sha256(const uint8_t *data, size_t len, uint8_t out_hash[VW_SHA256_DIGEST_SIZE]);

/* Pure C99 RFC-2104 HMAC-SHA256 for arbitrary key and message lengths (zero heap). */
void vw_hmac_sha256(
    const uint8_t *key,
    size_t key_len,
    const uint8_t *msg,
    size_t msg_len,
    uint8_t out_mac[VW_SHA256_DIGEST_SIZE]
);

#ifndef ESP_PLATFORM
/*
 * Host unit-test hook (non-ESP builds only): register an explicit 32-byte simulated
 * eFuse HMAC root secret for `vw_derive_key_from_efuse` / `vw_derive_model_key`.
 * Pass NULL to clear the test root key.
 */
void vw_security_set_test_root_key(const uint8_t root_key32[VW_HMAC_KEY_SIZE]);
#endif

/*
 * Derive a 32-byte subkey from the device's hardware-protected eFuse HMAC root secret
 * using `HMAC-SHA256(eFuse_root, domain_label[0..domain_len])`.
 * - On ESP_PLATFORM: uses ESP-IDF `psa_mac_compute` / eFuse HMAC peripheral (`HMAC_KEY4`).
 * - On host builds: uses the root key configured via `vw_security_set_test_root_key()`.
 * Fails closed (-1) if no root secret is available or hardware HMAC fails.
 */
int vw_derive_key_from_efuse(
    const uint8_t *domain_label,
    size_t domain_len,
    uint8_t out_key32[VW_HMAC_KEY_SIZE]
);

/*
 * Derive the 32-byte model-unsealing key (`VW_MODEL_KEY_DOMAIN`) for `vw_predict()`.
 * Returns 0 on success, -1 on failure.
 */
int vw_derive_model_key(uint8_t out_key32[VW_HMAC_KEY_SIZE]);

/*
 * Derive the 32-byte telemetry signing subkey (`VW_TELEMETRY_KEY_DOMAIN`) for
 * `vw_build_signed_packet()`. Returns 0 on success, -1 on failure.
 */
int vw_derive_telemetry_key(uint8_t out_key32[VW_HMAC_KEY_SIZE]);

/*
 * Format the deterministic canonical signing string:
 *   "{device_id}|{seq}|{fault_code}|{health_index:.4f}|{predicted_rul_s:.2f}"
 * Rejects `device_id` containing '|', '"', '\\', or ASCII control chars (< 0x20).
 * Returns written byte length (> 0) excluding NUL, or -1 on error/truncation.
 */
int vw_format_canonical_string(
    const char *device_id,
    uint64_t seq,
    const VwPrediction *pred,
    char *out_buf,
    size_t out_cap
);

/*
 * Build a signed JSON telemetry packet:
 *   {"device_id":"...","seq":...,"fault_code":...,"confidence":...,"health_index":...,"predicted_rul_s":...,"hmac":"<64-hex>"}
 * where `hmac` is lowercase hex RFC-2104 HMAC-SHA256 under `hmac_key[32]` over the
 * canonical signing string produced by `vw_format_canonical_string()`.
 * Returns written JSON byte length (> 0) excluding NUL, or -1 on error/truncation.
 */
int vw_build_signed_packet(
    const char *device_id,
    uint64_t seq,
    const VwPrediction *pred,
    const uint8_t hmac_key[VW_HMAC_KEY_SIZE],
    char *out_json,
    size_t out_cap
);

#ifdef __cplusplus
}
#endif

#endif /* VIREON_SECURITY_H */
