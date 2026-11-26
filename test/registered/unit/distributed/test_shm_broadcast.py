"""Tests for MessageQueue reader selection and connection paths."""

from types import SimpleNamespace
from unittest.mock import Mock, patch

from sglang.srt.distributed.device_communicators import shm_broadcast
from sglang.srt.distributed.device_communicators.shm_broadcast import Handle
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestMessageQueueNetworkNamespace(CustomTestCase):
    def test_local_readers_require_shared_memory_and_same_network_namespace(self):
        shared_namespace = (4, 100)
        self.assertEqual(
            shm_broadcast._get_local_reader_ranks(
                [True, True, False, True],
                [shared_namespace, shared_namespace, shared_namespace, (4, 101)],
                writer_rank=0,
            ),
            [1],
        )

    def test_different_network_namespaces_use_remote_reader_path(self):
        self.assertEqual(
            shm_broadcast._get_local_reader_ranks(
                [True, True], [(4, 100), (4, 101)], writer_rank=0
            ),
            [],
        )

    def test_different_physical_nodes_use_remote_reader_path(self):
        namespace = (4, 100)
        self.assertEqual(
            shm_broadcast._get_local_reader_ranks(
                [True, False], [namespace, namespace], writer_rank=0
            ),
            [],
        )

    def test_unknown_namespace_fails_closed_to_remote_reader_path(self):
        self.assertEqual(
            shm_broadcast._get_local_reader_ranks(
                [True, True], [None, (4, 100)], writer_rank=0
            ),
            [],
        )
        with patch.object(shm_broadcast.os, "stat", side_effect=OSError):
            self.assertIsNone(shm_broadcast._get_network_namespace_id())

    def test_queue_preserves_local_and_remote_connection_configuration(self):
        local_socket = Mock()
        remote_socket = Mock()
        subscriber = Mock()
        context = Mock()
        context.socket.side_effect = [local_socket, remote_socket]
        buffer = Mock()

        with (
            patch.object(shm_broadcast, "Context", return_value=context),
            patch.object(shm_broadcast, "ShmRingBuffer", return_value=buffer),
            patch.object(shm_broadcast, "get_open_port", return_value=6100),
            patch.object(shm_broadcast.envs.SGLANG_PORT, "get", return_value=None),
        ):
            local_queue = shm_broadcast.MessageQueue(
                n_reader=1, n_local_reader=1, local_reader_ranks=[1]
            )
            self.assertIs(local_queue.buffer, buffer)
            self.assertIsNone(local_queue.remote_socket)
            self.assertEqual(local_queue.handle.local_reader_ranks, [1])
            local_socket.bind_to_random_port.assert_called_once_with(
                "tcp://127.0.0.1"
            )

            # Constructing a remote-only queue must advertise a reachable IP
            # and avoid creating a shared-memory ring buffer.
            context.socket.side_effect = [remote_socket]
            remote_queue = shm_broadcast.MessageQueue(
                n_reader=1,
                n_local_reader=0,
                connect_ip="10.0.0.1",
            )
            self.assertIsNone(remote_queue.buffer)
            self.assertIsNone(remote_queue.local_socket)
            self.assertEqual(remote_queue.handle.connect_ip, "10.0.0.1")
            self.assertIs(remote_queue.remote_socket, remote_socket)

            context.socket.side_effect = [subscriber]
            local_reader = shm_broadcast.MessageQueue.create_from_handle(
                Handle(
                    connect_ip="10.0.0.1",
                    local_reader_ranks=[1],
                    buffer=buffer,
                    local_subscribe_port=6102,
                ),
                rank=1,
            )
            self.assertTrue(local_reader._is_local_reader)
            subscriber.connect.assert_called_once_with("tcp://127.0.0.1:6102")

            subscriber.reset_mock()
            remote_reader = shm_broadcast.MessageQueue.create_from_handle(
                Handle(
                    connect_ip="10.0.0.1",
                    remote_subscribe_port=6101,
                ),
                rank=1,
            )
            self.assertTrue(remote_reader._is_remote_reader)
            subscriber.connect.assert_called_once_with("tcp://10.0.0.1:6101")

    def test_namespace_identity_uses_procfs_device_and_inode(self):
        with patch.object(
            shm_broadcast.os,
            "stat",
            return_value=SimpleNamespace(st_dev=4, st_ino=100),
        ) as stat:
            self.assertEqual(shm_broadcast._get_network_namespace_id(), (4, 100))
            stat.assert_called_once_with("/proc/self/ns/net")

    def test_process_group_creation_uses_namespace_aware_reader_count(self):
        group = object()

        def gather_same_namespace(output, value, group):
            output[:] = [(4, 100), (4, 100)]

        def gather_separate_namespace(output, value, group):
            output[:] = [(4, 100), (4, 101)]

        with (
            patch.object(shm_broadcast.dist, "get_rank", return_value=0),
            patch.object(shm_broadcast.dist, "get_world_size", return_value=2),
            patch.object(
                shm_broadcast.dist,
                "get_process_group_ranks",
                return_value=[0, 1],
            ),
            patch.object(shm_broadcast.dist, "broadcast_object_list"),
            patch.object(
                shm_broadcast.dist,
                "all_gather_object",
                side_effect=[gather_same_namespace, gather_separate_namespace],
            ) as gather,
            patch.object(
                shm_broadcast,
                "_get_network_namespace_id",
                return_value=(4, 100),
            ),
            patch(
                "sglang.srt.distributed.parallel_state.in_the_same_node_as",
                return_value=[True, True],
            ),
            patch.object(shm_broadcast, "MessageQueue") as message_queue,
        ):
            shm_broadcast.MessageQueue.create_from_process_group(
                group, max_chunk_bytes=16, max_chunks=2
            )
            self.assertEqual(message_queue.call_args.kwargs["n_local_reader"], 1)

            shm_broadcast.MessageQueue.create_from_process_group(
                group, max_chunk_bytes=16, max_chunks=2
            )
            self.assertEqual(message_queue.call_args.kwargs["n_local_reader"], 0)
            self.assertEqual(gather.call_count, 2)


if __name__ == "__main__":
    import unittest

    unittest.main()
