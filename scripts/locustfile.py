from locust import HttpUser, task, between
import random

class FraudAPIUser(HttpUser):
    # More realistic user pacing (1-3 seconds between requests)
    wait_time = between(1, 3)

    @task
    def predict_fraud(self):
        payload = {
            "features": {
                "TransactionAmt": random.uniform(10.0, 500.0),
                "ProductCD": random.choice(["W", "C", "H", "R", "S"]),
                "card1": random.randint(1000, 18000),
                "P_emaildomain": "gmail.com"
            }
        }
        # Using a timeout to prevent hang-ups
        with self.client.post("/predict", json=payload, timeout=10, catch_response=True) as response:
            if response.status_code == 200:
                response.success()
            else:
                response.failure(f"Status code: {response.status_code}")
