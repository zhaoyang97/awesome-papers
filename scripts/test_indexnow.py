import io
import json
import unittest
from unittest.mock import MagicMock, call, patch
from urllib.error import HTTPError

import indexnow_submit as indexnow


def rejected(code, error):
    return HTTPError(indexnow.INDEXNOW_ENDPOINT, code, "rejected", {},
                     io.BytesIO(json.dumps({"errorCode": error}).encode()))


class SubmissionTests(unittest.TestCase):
    urls = ["https://awesome.papernotes.org/"]

    @patch("indexnow_submit.time.sleep")
    @patch("indexnow_submit.urllib.request.urlopen")
    def test_verification_pending_can_recover(self, send, sleep):
        response = MagicMock()
        response.__enter__.return_value.status = 200
        send.side_effect = [rejected(403, "SiteVerificationNotCompleted"), response]
        self.assertEqual(indexnow.submit_indexnow(self.urls, "test", False), 0)
        self.assertEqual(send.call_count, 2)
        sleep.assert_called_once_with(15)

    @patch("indexnow_submit.time.sleep")
    @patch("indexnow_submit.urllib.request.urlopen")
    def test_verification_retry_is_bounded(self, send, sleep):
        send.side_effect = [rejected(403, "SiteVerificationNotCompleted") for _ in range(4)]
        self.assertEqual(indexnow.submit_indexnow(self.urls, "test", False), 1)
        self.assertEqual(send.call_count, 4)
        self.assertEqual(sleep.call_args_list, [call(15), call(30), call(60)])

    @patch("indexnow_submit.time.sleep")
    @patch("indexnow_submit.urllib.request.urlopen")
    def test_other_forbidden_responses_are_not_retried(self, send, sleep):
        send.side_effect = rejected(403, "InvalidKey")
        self.assertEqual(indexnow.submit_indexnow(self.urls, "test", False), 1)
        send.assert_called_once()
        sleep.assert_not_called()


if __name__ == "__main__":
    unittest.main()
