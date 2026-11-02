"""독립적인 수학 성질과 causal 동작을 검증한다: python -m unittest discover -s code"""
import importlib.util
import pathlib
import unittest

ROOT = pathlib.Path(__file__).parent
def load(name, file):
    spec = importlib.util.spec_from_file_location(name, ROOT / file)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m

class Examples(unittest.TestCase):
    def test_patch_order_and_projection(self):
        m = load('image', '01_image_tokens.py')
        self.assertEqual(m.patches(m.image), [[1]*4, [0]*4, [0]*4, [1]*4])
        self.assertEqual(m.project([1]*4), [2, 2, 0])

    def test_linear_implementations_and_causality(self):
        m = load('attention', '02_attention.py')
        q = [[1,0],[0,1],[1,1]]
        k = [[1,1],[1,0],[0,1]]
        v = [[1,0],[0,2],[2,1]]
        a, b = m.linear_explicit(q,k,v), m.linear_recurrent(q,k,v)
        for x,y in zip(a,b):
            for i,j in zip(x,y): self.assertAlmostEqual(i,j)
        changed = [[1,0],[0,2],[999,-999]]
        self.assertEqual(m.linear_recurrent(q,k,v)[:2], m.linear_recurrent(q,k,changed)[:2])
        self.assertEqual(m.softmax_causal(q,k,v)[:2], m.softmax_causal(q,k,changed)[:2])
        self.assertNotEqual(m.softmax_causal(q,k,v)[-1], a[-1])

    def test_adapter_gradient_and_learning(self):
        m = load("adapter", "04_train_adapter.py")
        W = [[0.1, -0.2], [0.3, 0.4]]
        x, target = [0.4, 0.6], 1
        _, grad = m.loss_and_gradient(x, target, W)
        eps = 1e-6
        for i in range(2):
            for j in range(2):
                W[i][j] += eps
                plus, _ = m.loss_and_gradient(x, target, W)
                W[i][j] -= 2 * eps
                minus, _ = m.loss_and_gradient(x, target, W)
                W[i][j] += eps
                self.assertAlmostEqual(grad[i][j], (plus-minus)/(2*eps), places=7)
        W, history = m.train()
        self.assertLess(history[-1], history[0])
        for x, target in m.DATA:
            p = m.probabilities(m.logits(x, W))
            self.assertEqual(max(range(2), key=p.__getitem__), target)

    def test_video_budget(self):
        m = load('video', '03_video_budget.py')
        self.assertEqual(m.budget(10,1,224,224,16,100), (10,196,1960,2060))
        with self.assertRaises(ValueError): m.budget(10,1,225,224,16,100)

if __name__ == '__main__': unittest.main()
