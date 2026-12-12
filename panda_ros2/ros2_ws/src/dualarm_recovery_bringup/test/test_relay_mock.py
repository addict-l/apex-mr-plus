"""Execute the optimized table relay with a physical box obstructing its buffer."""
import unittest
import pytest

from dualarm_interfaces.srv import CompileTpg
from test_relay_comparison import relay_case, transfer_order
from workcell_client import WorkcellClient, mock_system


@pytest.mark.launch_test
def generate_test_description():
    return mock_system("dual")


class TestObstructedRelay(unittest.TestCase):
    def test_relay_execution(self):
        client = WorkcellClient(self, "dual")
        request = relay_case(client.plan("relay_zone"), "optimized", False, True,
                             {arm: client.q(arm) for arm in client.arms})
        result = client.call(CompileTpg, "/compile_tpg", request, 240.)
        self.assertTrue(result.success, result.failure_reason)
        transfer_order(result.graph)
        client.complete("relay_obstructed", result.graph, require_parallel=False)
