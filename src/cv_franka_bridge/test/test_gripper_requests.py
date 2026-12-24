"""Order of the gripper requests: the newest one always wins."""
from types import SimpleNamespace

import pytest

pytest.importorskip('hand_interfaces')
rclpy = pytest.importorskip('rclpy')

from cv_franka_bridge.cv_franka_bridge import CvFrankaBridge, TRACKING  # noqa: E402, I100

OPEN, CLOSE = True, False


class Future:
    """A future that is already done."""

    def __init__(self, value=None, error=None):
        self.value, self.error = value, error

    def result(self):
        if self.error is not None:
            raise self.error
        return self.value


def finished(success):
    return Future(SimpleNamespace(result=SimpleNamespace(success=success, error='')))


@pytest.fixture
def bridge():
    rclpy.init(args=['--ros-args', '-p', 'gripper_mode:=none'], domain_id=97)
    node = CvFrankaBridge()
    node.gripper_mode = 'franka'
    node.sent = []

    def send(open_gripper):
        node.sent.append(open_gripper)
        node.gripper_open = open_gripper
        node.gripper_busy = True

    node._send_gripper_goal = send
    yield node
    node.destroy_node()
    rclpy.shutdown()


def test_repeated_requests_are_sent_once(bridge):
    bridge.command_gripper(CLOSE)
    bridge.command_gripper(CLOSE)
    bridge._gripper_result(finished(True))
    bridge.command_gripper(CLOSE)
    assert bridge.sent == [CLOSE]


def test_a_request_made_while_busy_is_sent_afterwards(bridge):
    bridge.command_gripper(CLOSE)
    bridge.command_gripper(OPEN)
    assert bridge.sent == [CLOSE]
    bridge._gripper_result(finished(True))
    assert bridge.sent == [CLOSE, OPEN]


def test_going_back_cancels_the_waiting_request(bridge):
    # Close, open, close again while the first one is still running: the object that
    # is being grasped must not be dropped.
    bridge.state = TRACKING
    bridge.command_gripper(CLOSE)
    bridge.command_gripper(OPEN)
    assert bridge._pending_action('Closed_Fist') == 'CLOSE GRIPPER'
    assert bridge._pending_action('Open_Palm') == ''
    bridge.command_gripper(CLOSE)
    bridge._gripper_result(finished(True))
    assert bridge.sent == [CLOSE]


def test_a_failed_request_can_be_repeated(bridge):
    bridge.command_gripper(CLOSE)
    bridge._gripper_result(finished(False))
    bridge.command_gripper(CLOSE)
    bridge._gripper_goal_response(Future(error=RuntimeError('no connection')))
    bridge.command_gripper(CLOSE)
    assert bridge.sent == [CLOSE, CLOSE, CLOSE]
