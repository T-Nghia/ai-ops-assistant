# API and Data Policy

## API Rate Limits
The public API enforces a default rate limit of 100 requests per minute per
API key. Enterprise tier customers can request an increase up to 1,000
requests per minute by contacting the partnerships team. Exceeding the
limit returns a 429 status code with a `Retry-After` header.

## API Key Rotation
API keys must be rotated every 180 days. Keys that have not been rotated
within 200 days are automatically disabled, and the account owner receives
a warning email 14 days before expiration. Rotation can be self-served via
the developer dashboard.

## Data Retention
User activity logs are retained for 90 days, after which they are
automatically purged. Financial and billing records are retained for 7
years to comply with accounting regulations. Any request to delete a user
account triggers a 30-day soft-delete grace period before permanent
deletion.

## PII Handling
Personally identifiable information (name, email, phone number, address)
must never be logged in plaintext application logs. All PII fields in the
database are encrypted at rest using AES-256. Any new feature that
collects additional PII fields requires sign-off from the Data Privacy
team before shipping.

## Third-party Data Sharing
Customer data is never sold to third parties. Data may be shared with
approved sub-processors (e.g., cloud hosting, email delivery) strictly for
service operation, and each sub-processor is listed publicly on the
company's Trust & Security page.
