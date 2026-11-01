from unittest.mock import patch

import pytest


@pytest.mark.e2e
class TestAdminAPI:
    def test_approve_without_token(self, test_client):
        """未携带鉴权凭证，必须被拦截返回 401/403"""
        resp = test_client.post(
            "/admin/approve/some_thread", json={"approved": True, "approver": "hacker"}
        )
        # 假设你使用了 verify_admin 依赖
        assert resp.status_code in [401, 403]

    def test_get_pending_list(self, test_client):
        """查询待办列表"""
        # 假设这里不需要鉴权，或者我们直接 Mock 鉴权
        with patch("api.admin.list_pending_approvals") as mock_list:
            mock_list.return_value = [{"thread_id": "t1", "order_id": "DD001"}]
            resp = test_client.get("/admin/pending-approvals")
            assert resp.status_code == 200
            assert resp.json()["count"] == 1
