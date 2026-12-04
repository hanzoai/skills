# FanOS Fans Module (CRM, Identity, Loyalty & GDPR Consent)

Unified tenant-isolated fan records, memberships, entitlements, and live GDPR consent ledger.

- Endpoints: `GET /api/fans`, `POST /api/fans/:id/consent`
- Revoking `marketing` or `personalization` consent immediately causes Fan-1 `offer_eligibility` to return `deny`.
