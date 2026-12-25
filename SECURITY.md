# Security

This is a benchmark and reference implementation, not a hardened product. Know
these limits before exposing it to a network.

## Reporting

Please report security problems privately to the author (Kumail Raza) through the
contact on the GitHub profile, not in a public issue. Expect a reply within a week.

## What is and is not protected

- **Tenant auth** is optional (`auth.required`). With it off, the `X-Tenant` header
  picks the tenant, so anyone can spend any tenant's quota. Turn it on outside a lab.
- **API keys** are compared as plain strings from the config file. There is no
  hashing, rotation or per-key scope.
- **Admin endpoints**: `/v1/gateway/drain` needs `GATEWAY_ADMIN_TOKEN`.
  `/v1/gateway/stats` and `/metrics` have no auth and show per-tenant usage and cost;
  keep them on an internal network.
- **Upstream credentials** come from environment variables named in the config
  (`api_key_env`). They are never logged by the gateway.
- **Caches** are keyed per tenant (exact cache, semantic partitions and request
  coalescing). Versions before 0.2.0 shared cache entries across tenants; that was
  fixed while writing this file.
- **Redis** is assumed to be on a trusted network without auth in the default
  compose file. Use `rediss://` with a password for anything else.
- **Prompt content** may be stored in memory (caches, idempotency buffers) and in
  Redis for up to the configured TTLs.
- The mock provider and the load generator are test tools; do not expose them.
