from __future__ import annotations

import json
import os
import unittest
from unittest.mock import patch

from pipelines.lambda_trigger import lambda_handler


class TestPipelineAutomation(unittest.TestCase):
    @patch("pipelines.lambda_trigger.boto3.client")
    def test_lambda_handler_starts_pipeline(self, mock_client) -> None:
        sm_client = mock_client.return_value
        sm_client.start_pipeline_execution.return_value = {"PipelineExecutionArn": "arn:test"}

        os.environ["PIPELINE_NAME"] = "FraudDetectionPipeline"
        event = {
            "Records": [
                {
                    "Sns": {
                        "Message": json.dumps({"trigger_reason": "drift_detected"}),
                    }
                }
            ]
        }
        response = lambda_handler(event, None)
        self.assertEqual(response["statusCode"], 200)
        self.assertTrue(sm_client.start_pipeline_execution.called)


if __name__ == "__main__":
    unittest.main()
