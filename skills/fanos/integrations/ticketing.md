# FanOS Ticketing Integration (Same-Origin Seat-Hold Adapter Contract)

Generic adapter contract for connecting any primary stadium or venue box-office provider into Hanzo Commerce + Fan-1 risk clearance:
- `GET /v1/ticketing/events/:eventKey/blocks/:block` -> `{ asOf, test, maxPerOrder, free: [...] }`
- `POST /v1/ticketing/events/:eventKey/orders` -> `201 { checkout, commerce_order_id, fan1_decision_id }` or `409 { taken }`
- `GET /v1/ticketing/checkout/:id` -> Same-origin checkout receipt with integer minor-unit pricing and Hanzo Commerce ledger attribution.
