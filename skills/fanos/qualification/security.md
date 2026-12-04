# FanOS Security & Governance Guarantees

- Logical tenant isolation enforced on every query (`tenant_id`)
- Policy lattice `allow < ask < deny` cannot be relaxed by models
- Fan-2 cannot authorize transactions; Fan-1 cannot generate free-form text
- Immutable audit trail (`audit_log`) and zero cross-tenant private data pooling
