# Northwind Analytics — Developer API

Northwind offers a REST API for teams that want to pull metrics into their own systems.

## Access
- The API is available on the Pro and Business plans.
- Authentication uses a bearer API key, generated from Settings → Developer.
- The base URL is https://api.northwind.example/v1.

## Rate limits
- Pro plan: 60 requests per minute.
- Business plan: 600 requests per minute.
- Exceeding the limit returns HTTP 429 with a Retry-After header.

## Key endpoints
- GET /metrics — list available metrics in your workspace.
- GET /metrics/{id}/values — fetch time-series values for a metric.
- POST /reports/export — trigger a CSV or PDF export of a dashboard.

## Webhooks
You can register webhooks to receive a POST request when a scheduled report finishes or
when a metric alert fires. Webhook payloads are signed with an HMAC-SHA256 signature.
