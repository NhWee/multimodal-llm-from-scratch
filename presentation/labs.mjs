const controls = (html) => `<div class="lab-controls">${html}</div>`;
const select = (label, key, options, selected) => `<label>${label}<select data-control="${key}">${options.map(([v,t])=>`<option value="${v}"${v===selected?' selected':''}>${t}</option>`).join('')}</select></label>`;
const panel = (title, body) => `<div class="lab-panel"><h3>${title}</h3>${body}</div>`;
const value = key => `<div data-output="${key}"></div>`;
const code = text => `<pre class="lab-code">${text}</pre>`;
const shell = (id, head, body, foot) => `<div class="lab" data-lab="${id}">${head}<div class="lab-columns">${body}</div><div class="lab-foot">${foot}</div></div>`;
export const labs = {
 temporal: shell('temporal',controls(select('Frame index','frame',[['0','t = 0'],['1','t = 1'],['2','t = 2']])+select('Patch index','patch',[['0','p = 0'],['1','p = 1']])+select('Time signal','time',[['on','On'],['off','Off']])),
  panel('1. Same content, different position',value('content')+'<p>Keep patch content fixed; change frame or patch index.</p>')+
  panel('2. Spatial and temporal lookup',value('signals')+code('space = space_table[patch_id]\ntime = time_table[frame_id]'))+
  panel('3. Position-aware vector',value('positioned')+code('x = content + space + time')),
  'Fixed 2-D teaching values. Additive position signals are not Qwen2-VL M-RoPE or learned motion.'),
 pipeline_intro: shell('pipeline_intro',controls(select('Text input','text_length',[['2','Question · inference'],['3','Question + answer · training']])),
  panel('1. Image → patch features',value('image_shape')+code('patches = self.patch(image)\npatches = patches.flatten(2)\npatches = patches.transpose(1, 2)')+'<p>One 8 × 8 synthetic grayscale image.</p>')+
  panel('2. Encoder → projector',value('vision_shape')+code('encoded = self.encoder(patches + self.pos)\nvisual = self.projector(encoded)')+'<p>Contextualize patches, then match GPT width.</p>')+
  panel('3. GPT input sequence',value('decoder_shape')+code('text = self.tok(text_ids)\nx = torch.cat([visual, text], dim=1)')+'<p>Visual positions precede text positions.</p>'),
  'Shapes are from the trainable tiny_vlm.py example; its vision encoder is not pretrained.'),
 convolution: shell('convolution',controls(select('Kernel size','kernel',[['2','2 × 2'],['3','3 × 3']])+select('Stride','stride',[['2','2 pixels'],['1','1 pixel']])+select('Filter','filter',[['edge','Vertical edge'],['mean','Average']])),
  panel('1. Input image · 6 × 6',value('image')+'<p>Highlighted pixels feed the selected output.</p>')+
  panel('2. Shared filter',value('kernel')+value('formula')+code('y = F.conv2d(image, weight,\n             stride=stride)'))+
  panel('3. Output feature map',value('map')+value('result')+'<p>Select an output cell · darker means larger magnitude.</p>'),
  'Toy example: one grayscale channel, one filter, no padding or bias. PyTorch computes cross-correlation.'),
 projection: shell('projection',controls(select('Select patch','patch',[['0','Patch 1'],['1','Patch 2'],['2','Patch 3'],['3','Patch 4']])+select('Filter weights','weights',[['edge','Edge-sensitive'],['mean','Average']])),
  panel('1. 2 × 2 grayscale patch',value('pixels')+'<p>Pixel intensities are toy values from 0 to 1.</p>')+
  panel('2. Shared linear filter',value('calculation')+code('feature = (patch * weights).sum()'))+
  panel('3. One feature per patch',value('features')+'<p>The same weights are applied at every location.</p>'),
  'A single output channel is shown; real embeddings use many filters and a bias.'),
 vision: shell('vision',controls(select('Query patch','query',[['0','Patch 1'],['1','Patch 2'],['2','Patch 3'],['3','Patch 4']])),
  panel('1. Four patch features',value('tokens')+'<p>Choose which patch reads the other patches.</p>')+
  panel('2. Bidirectional attention',value('bars'))+
  panel('3. Contextual feature',value('result')+code('weights = softmax(q @ k.T)\noutput = weights @ values')),
  'A one-head numerical toy; unlike causal decoding, every patch can be read.'),
 sequence: shell('sequence',controls(select('Visual vectors','count',[['4','4 · toy model'],['2','2 · hypothetical'],['6','6 · hypothetical']])),
  panel('1. Visual prefix',value('visual')+'<p>The projector matches the decoder width.</p>')+
  panel('2. Text embeddings',value('text')+'<p>Text IDs also become width-48 vectors.</p>')+
  panel('3. Decoder input',value('combined')+code('x = torch.cat([visual, text], dim=1)')),
  'Only the sequence length changes; every vector in this toy has width 48.'),
 loss: shell('loss',controls(select('Prediction position','position',[['q','QUESTION'],['a','ANSWER'],['v','visual prefix']])),
  panel('1. Decoder input',value('sequence')+'<p>Click a position in the selector to inspect its target.</p>')+
  panel('2. Next-token target',value('target')+code('loss = cross_entropy(logits, targets,\n                     ignore_index=-100)'))+
  panel('3. Gradient contribution',value('explanation')),
  'Ignoring a target in the loss does not hide that position from attention.'),
 video: shell('video',controls(select('Sampling stride','stride',[['1','Every frame'],['2','Every 2nd frame'],['3','Every 3rd frame']])+select('Patches per frame','patches',[['4','4'],['16','16'],['64','64']])),
  panel('1. Original video',value('frames')+'<p>Six synthetic frames; the dot moves over time.</p>')+
  panel('2. Sampled frames',value('sampled')+'<p>Frame order is retained.</p>')+
  panel('3. Visual token budget',value('total')+code('visual_tokens = n_frames * patches_per_frame')),
  'Illustrative frame sampling; actual models may merge tokens or use spatiotemporal patches.'),
 attention: shell('attention',controls(select('Query position','query',[['0','Token 1'],['1','Token 2'],['2','Token 3'],['3','Token 4']],'2')+select('Mask','mask',[['causal','Causal'],['none','No mask']])),
  panel('1. Query · key scores',value('scores')+'<p>Gray entries are masked before softmax.</p>')+
  panel('2. Softmax weights',value('bars'))+
  panel('3. Weighted value sum',value('result')+code('scores = q @ k.T / sqrt(d)\nweights = softmax(scores + mask)\nout = weights @ v')),
  'The numbers are computed live with a single 2-dimensional head and scalar values.'),
 flash: shell('flash',controls('<button type="button" data-action="previous">← Previous tile</button><button type="button" data-action="next">Next tile →</button><button type="button" data-action="reset">Reset</button>'),
  panel('1. Scores in two tiles',value('tiles')+'<p>Final query position: all four keys are visible.</p>')+
  panel('2. Running softmax state',value('state')+code('new_m = max(m, scores.max())\na = exp(m - new_m)\nl = a * l + exp(scores - new_m).sum()'))+
  panel('3. Accumulated output',value('result')+code('out = weighted_sum / l')),
  'Online softmax is evaluated here on a toy row; this browser demo is not a GPU kernel.'),
 linear: shell('linear',controls(select('Time step','step',[['0','t = 1'],['1','t = 2'],['2','t = 3'],['3','t = 4']])),
  panel('1. Current key and value',value('input')+'<p>Positive 2-D features are given directly.</p>')+
  panel('2. Recurrent state',value('state')+code('S = S + phi_k * v  # scalar v\nz = z + phi_k'))+
  panel('3. Query reads the state',value('result')+code('out = (phi_q @ S) / (phi_q @ z)')),
  'The pairwise check uses the same kernel. This is not ordinary softmax attention.')
};
