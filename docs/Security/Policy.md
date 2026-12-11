# Security Policy

## Authentication
- Auth tokens expire in 30 min.
- Passwords must be at least 12 characters and rotated every 90 days.
- All admin actions require a second factor.

## Data
- Customer data never leaves the production database.
- Logs must not contain tokens, passwords or API keys.
