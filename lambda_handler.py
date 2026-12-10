import json
from scoring import score


def handler(event, context):
    """AWS Lambda entry point (use with API Gateway)."""
    body = event.get("body", event)
    tx = json.loads(body) if isinstance(body, str) else body
    return {
        "statusCode": 200,
        "headers": {"Content-Type": "application/json"},
        "body": json.dumps(score(tx)),
    }
