import unittest

import pytest
from workcell_client import WorkcellClient, mock_system


@pytest.mark.launch_test
def generate_test_description():
    return mock_system("dual")


class TestDualArm(unittest.TestCase):
    def test_tower_concurrent_execution(self):
        client = WorkcellClient(self, "dual")
        graph = client.compile(client.plan("tower"))
        self.assertEqual({e.edge_type for e in graph.edges}, {1, 2})
        client.complete("tower", graph)
