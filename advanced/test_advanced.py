import unittest
import torch
import torch.nn.functional as F
from tiny_vlm import (TinyVLM, VisionEncoder, build_batch, train, answer_logits,
                      VOCAB, BOS, QUESTION, LEFT, RIGHT, EOS, IGNORE)
from attention_lab import manual_causal, tiled_online_causal, kernel_pairwise, kernel_recurrent
from video_tokens import encode_frames

class AdvancedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(3)

    def test_mask_and_shift_alignment(self):
        image, text, targets, answer = build_batch(8)
        self.assertEqual(tuple(image.shape), (8,1,8,8))
        self.assertTrue((targets[:,:5] == IGNORE).all())
        self.assertTrue(torch.equal(targets[:,5], answer))
        self.assertTrue((targets[:,6] == EOS).all())
        self.assertTrue(torch.equal(text[:,2], answer))
        self.assertEqual(tuple(TinyVLM()(image,text).shape), (8,7,len(VOCAB)))

    def test_decoder_causality(self):
        model = TinyVLM().eval()
        x, text, _, _ = build_batch(4)
        changed = text.clone()
        changed[:,2] = torch.where(changed[:,2] == LEFT, RIGHT, LEFT)
        with torch.no_grad():
            a,b = model(x,text), model(x,changed)
        torch.testing.assert_close(a[:,:6], b[:,:6])

    def test_attention_outputs_gradients_and_causality(self):
        q,k,v = [torch.randn(2,2,7,5,requires_grad=True) for _ in range(3)]
        a = manual_causal(q,k,v)
        b = F.scaled_dot_product_attention(q,k,v,is_causal=True,dropout_p=0.)
        torch.testing.assert_close(a,b,atol=1e-6,rtol=1e-5)
        tiled = tiled_online_causal(q,k,v,block=3)
        torch.testing.assert_close(a,tiled,atol=1e-6,rtol=1e-5)
        p,r = kernel_pairwise(q,k,v), kernel_recurrent(q,k,v)
        torch.testing.assert_close(p,r,atol=1e-6,rtol=1e-5)
        gp = torch.autograd.grad(p.sum(), (q,k,v), retain_graph=True)
        gr = torch.autograd.grad(r.sum(), (q,k,v))
        for x,y in zip(gp,gr): torch.testing.assert_close(x,y,atol=2e-6,rtol=2e-5)
        changed = v.detach().clone(); changed[:,:,5:] += 100
        torch.testing.assert_close(kernel_recurrent(q.detach(),k.detach(),v.detach())[:,:,:5],
                                   kernel_recurrent(q.detach(),k.detach(),changed)[:,:,:5])

    def test_video_frame_order(self):
        encoder = VisionEncoder().eval()
        a = torch.randn(2,3,1,8,8)
        with torch.no_grad():
            out=encode_frames(encoder,a)
            manual=encoder(a[1,2].unsqueeze(0))[0]
        self.assertEqual(tuple(out.shape), (2,3,4,48))
        torch.testing.assert_close(out[1,2],manual,rtol=1e-5,atol=1e-6)

    def test_toy_training_uses_image(self):
        model,acc = train(steps=140,batch_size=32)
        self.assertGreater(acc,.95)
        # Controlled intervention: same prompt, flip the bright half.
        images = torch.zeros(2,1,8,8); images[0,:,:,0:4]=1; images[1,:,:,4:8]=1
        with torch.no_grad(): pred = answer_logits(model,images).argmax(-1).tolist()
        self.assertEqual(pred,[LEFT,RIGHT])

if __name__ == '__main__': unittest.main()
