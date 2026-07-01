# Deferred Work

Modules deferred from the initial Quick Dev spec (multimodal-video-generation).
Each is independently shippable as a future spec.

## Module 2: Fine-tuning (SFT + LoRA/QLoRA)
- Supervised fine-tuning on nuScenes domain data
- LoRA and QLoRA for memory-efficient fine-tuning on Colab T4
- Dataset formatting and tokenization for multimodal inputs
- Learning: what fine-tuning is, when to use it vs training from scratch

## Module 3: RLHF
- Build a reward model that scores generated video quality
- PPO training loop to optimize the generator against the reward model
- DPO as a simpler alternative to PPO
- Learning: what RLHF is, reward hacking, KL divergence penalty

## Module 4: LLM as Judge (Gemini 2.0 Flash)
- Automated evaluation pipeline using Gemini 2.0 Flash (Google AI Studio free tier)
- Multimodal prompting: send video frames + scoring rubric to Gemini
- Parse structured scores (realism, consistency, depth accuracy)
- Compare LLM judge scores vs human ratings to calibrate trust
- Learning: what LLM-as-judge means, prompt design for evaluation, failure modes

## Module 5: Optimization
- Mixed precision training (torch.amp)
- Gradient checkpointing for large models
- Post-training quantization (INT8 via torch.quantization)
- TensorBoard monitoring (free, no account needed)
- Learning: why optimization matters, trade-offs between speed/memory/quality
