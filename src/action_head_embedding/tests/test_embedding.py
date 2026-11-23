"""CPU tests of BF16 hook, autograd and export semantics without Qwen download."""
import unittest

import torch
from torch import nn

from action_head_embedding.policy import (EmbodimentFlowMatchingLoss,
                                          replace_embodiment_during_forward)


class TinyQwen(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(16, 8, dtype=torch.bfloat16)
        self.transformer = nn.Linear(8, 8, dtype=torch.bfloat16)

    def get_input_embeddings(self):
        return self.embedding

    def forward(self, ids):
        return self.transformer(self.embedding(ids))


class TinyInterface(nn.Module):
    def __init__(self, tiny):
        super().__init__()
        self.model = tiny


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.qwen = TinyInterface(TinyQwen())
        self.action_model = nn.Linear(8, 1, dtype=torch.float32)
        self.embodied_action_token_id = 7


class TinyPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = TinyModel()
        self.qwen_model = self.model.qwen.model
        self.head = self.model.action_model
        self.qwen_model.requires_grad_(False)

    def forward(self, batch, reduction='none'):
        embedding = self.qwen_model(batch['ids'])[:, -1].float()
        action = self.head(embedding).squeeze(-1)
        loss = (action - batch['target']).square()
        return loss, {'loss': float(loss.detach().mean())}


class EmbodimentTests(unittest.TestCase):
    def test_identity_initially_and_gradients_flow_only_to_new_vector(self):
        torch.manual_seed(345)
        policy = TinyPolicy()
        wrapper = EmbodimentFlowMatchingLoss(policy, gradient_checkpointing=False)
        self.assertEqual(wrapper.embodied_embedding.dtype, torch.bfloat16)
        ids = torch.tensor([[2, 7, 7], [4, 7, 7]], dtype=torch.long)
        original_table = policy.qwen_model.embedding.weight.detach().clone()
        original = policy.qwen_model(ids)
        with replace_embodiment_during_forward(
                policy.qwen_model.get_input_embeddings(), 7, wrapper.embodied_embedding) :
            changed = policy.qwen_model(ids)
        self.assertTrue(torch.equal(original, changed))
        self.assertEqual(wrapper.embodied_embedding.shape, original_table[7].shape)
        optim = torch.optim.AdamW(
            [wrapper.embodied_embedding, *policy.head.parameters()],
            lr=0.02, weight_decay=0
        )
        wrapper.train()
        for _ in range(2):
            loss = wrapper({'ids': ids, 'target': torch.tensor([1.0, -1.0])}).mean()
            loss.backward()
            self.assertIsNotNone(wrapper.embodied_embedding.grad)
            self.assertGreater(torch.linalg.vector_norm(wrapper.embodied_embedding.grad.float()).item(), 0)
            self.assertTrue(all(p.grad is None for p in policy.qwen_model.parameters()))
            optim.step()
            optim.zero_grad(set_to_none=True)
        self.assertTrue(torch.equal(policy.qwen_model.embedding.weight, original_table))
        trained = wrapper.embodied_embedding.detach().clone()
        wrapper.synchronize_export_embedding()
        self.assertTrue(torch.equal(policy.qwen_model.embedding.weight[7], trained))
        for row in range(16):
            if row != 7:
                self.assertTrue(torch.equal(policy.qwen_model.embedding.weight[row], original_table[row]))
        # On resume, the already-updated exported row can initialize the new parameter.
        wrapper_restored = EmbodimentFlowMatchingLoss(policy, gradient_checkpointing=False)
        self.assertTrue(torch.equal(wrapper_restored.embodied_embedding, trained))

    def test_hook_only_replaces_matching_positions(self):
        embedding = nn.Embedding(11, 4, dtype=torch.bfloat16)
        vector = nn.Parameter(torch.tensor([7., 6., 5., 4.], dtype=torch.bfloat16))
        indices = torch.tensor([[3, 8, 2, 8], [8, 0, 1, 2]])
        expected = embedding(indices).detach().clone()
        with replace_embodiment_during_forward(embedding, 8, vector):
            actual = embedding(indices)
        self.assertTrue(torch.equal(actual[indices != 8], expected[indices != 8]))
        self.assertTrue(torch.equal(actual[indices == 8], vector.expand(3, -1)))
        self.assertEqual(len(embedding._forward_hooks), 0)


if __name__ == '__main__':
    unittest.main()
