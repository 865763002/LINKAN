"""Official UniMedCLIP MedCLIPSeg network; see SOURCE.md for integration changes."""
import torch
import torch.nn as nn
from torch.nn import functional as F
from typing import Optional
from .tokenizer import HFTokenizer
from .layers import PVL_Adapter
from .scale_block import ScaleBlock

class CustomCLIP(nn.Module):
    def __init__(self, cfg, clip_model, output_hidden_states=False):
        super(CustomCLIP, self).__init__()

        self.cfg = cfg
        self.vision_model = clip_model.visual
        self.text_model = clip_model.text_encoder
        self.logit_scale = clip_model.logit_scale
        self.temperature = cfg.MODEL.TEMPERATURE
        self.fusion_stages = cfg.MODEL.LAYERS
        
        if(cfg.MODEL.BACKBONE == "ViT-B/16"):
            self.embed_dim = 768
            self.patch_size = 16
            self.text_proj_dim = 512   

        elif(cfg.MODEL.BACKBONE == "ViT-L/14"):
            self.embed_dim = 1024
            self.patch_size = 14
            self.text_proj_dim = 768
            raise NotImplementedError("ViT-L/14 not implemented yet.")

        self.output_hidden_states = output_hidden_states
        self.dtype = self.text_model.transformer.dtype
        self.im_size = cfg.DATASET.SIZE
        self.device = cfg.MODEL.DEVICE

        self.tokenizer = HFTokenizer(
                            cfg.MODEL.TEXT_ENCODER,
                            context_length=256,
                            **{},)
        
        adapter_channels = cfg.MODEL.ADAPTER_DIM
        self.num_upscale = cfg.MODEL.NUM_UPSCALE
        self.beta = cfg.MODEL.BETA
        self.gate_init = cfg.MODEL.GATE_INIT
        
        self.mask_head = nn.Sequential(
            nn.Linear(self.text_proj_dim, self.text_proj_dim),
            nn.GELU(),
            nn.Linear(self.text_proj_dim, self.text_proj_dim),
            nn.GELU(),
            nn.Linear(self.text_proj_dim, self.text_proj_dim),
        )

        self.upscale = nn.Sequential(
            *[ScaleBlock(self.text_proj_dim) for _ in range(self.num_upscale)],
        )

        self.pvl_adapters = nn.ModuleList([
            PVL_Adapter(in_channels_vis=self.embed_dim, in_channels_txt=self.embed_dim, adapter_channels=adapter_channels, 
                            beta=self.beta, gate_init=self.gate_init)
            for _ in range(len(self.fusion_stages))
        ])

    def encode_text_image(self,  tokenized_prompts, text_prompts, image, 
                            attention_mask: Optional[torch.LongTensor] = None):

        if attention_mask is None:
            attention_mask = (tokenized_prompts != self.text_model.config.pad_token_id).long()

        x_txt = self.text_model.transformer.embeddings(
            inputs_embeds=text_prompts
        )

        extended_attention_mask = attention_mask[:, None, None, :]
        extended_attention_mask = extended_attention_mask.to(dtype=self.dtype)  # fp16 compatibility
        extended_attention_mask = (1.0 - extended_attention_mask) * torch.finfo(self.dtype).min

        x_img = self.vision_model.conv1(image)
        x_img = x_img.reshape(x_img.shape[0], x_img.shape[1], -1)  # shape = [*, width, grid ** 2]
        x_img = x_img.permute(0, 2, 1)  # shape = [*, grid ** 2, width]
        x_img = torch.cat(
            [self.vision_model.class_embedding.to(x_img.dtype) + torch.zeros(x_img.shape[0], 1, x_img.shape[-1], dtype=x_img.dtype, device=x_img.device),
             x_img], dim=1)  # shape = [*, grid ** 2 + 1, width]

        x_img = x_img + self.vision_model.positional_embedding.to(x_img.dtype)
        x_img = self.vision_model.ln_pre(x_img)
        x_img = x_img.permute(1, 0, 2)  # NLD -> LND

        hidden_states = []

        for i, (block, layer) in enumerate(zip(self.vision_model.transformer.resblocks,self.text_model.transformer.encoder.layer)):

            if(i in self.fusion_stages):

                vis_pvl, txt_pvl = self.pvl_adapters[self.fusion_stages.index(i)](x_img.transpose(1,0), x_txt)

                x_txt = x_txt + txt_pvl
                x_img = x_img + vis_pvl.transpose(1,0)

            x_img = block(x_img)
            x_txt = layer(x_txt, attention_mask=extended_attention_mask)

            hidden_states.append(x_img)
            x_txt = x_txt[0]

        x_img = x_img.permute(1, 0, 2)  # LND -> NLD

        x_img = self.vision_model.ln_post(x_img)

        if self.vision_model.proj is not None:
            x_img = x_img @ self.vision_model.proj

        pooled_out = x_txt[:, 0, :]
        projected = self.text_model.proj(pooled_out)
        x_txt = self.text_model.proj(x_txt)

        if self.output_hidden_states:
            return x_img, hidden_states, projected
        else:
            return x_img, projected


    def compute_seg_logits(self, image_features, text_features, B, H, W):
        # text_features: [B, D]  (projected)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        cls_token = image_features[:, 0, :]
        cls_token = cls_token / cls_token.norm(dim=-1, keepdim=True)

        seg_feats = image_features[:, 1:, :]  # [B, T_patches, C]
        seg_feats = seg_feats / seg_feats.norm(dim=-1, keepdim=True)
        # patch grid
        h_patch = H // self.patch_size
        w_patch = W // self.patch_size
        seg_feats = seg_feats.reshape(B, h_patch, w_patch, -1).permute(0,3,1,2)  # [B, C, h_patch, w_patch]

        seg_logits = torch.einsum(
            "bqc, bchw -> bqhw", self.mask_head(text_features).unsqueeze(1), self.upscale(seg_feats)
        ) 
        seg_logits = F.interpolate(seg_logits, self.im_size, mode="bilinear", align_corners=False).squeeze(1)

        return seg_logits, cls_token

    def soft_cross_entropy(self, pred_logits, soft_targets):
        log_probs = F.log_softmax(pred_logits, dim=-1)
        loss = -(soft_targets * log_probs).sum(dim=-1).mean()
        return loss

    def forward(self, image, text, num_samples=30):

        B, C, H, W = image.shape

        logit_scale = self.logit_scale.exp()

        tokenized_prompts = self.tokenizer(text).to(self.device)
        with torch.no_grad():
            prompts = self.text_model.transformer.embeddings.word_embeddings(tokenized_prompts).type(self.dtype)
        
        # regular forward
        image_features, text_features = self.encode_text_image(
            tokenized_prompts, prompts, image
        )

        seg_logits,cls_token = self.compute_seg_logits(image_features, text_features, 
                                                B,H,W)
        
        if(self.training):

            patch_logits = image_features[:, 1:, :]
            patch_logits = patch_logits / patch_logits.norm(dim=-1, keepdim=True)
            patch_mean = patch_logits.mean(dim=1)  # shape: (B, D)

            # Compute logits
            logits_per_image = (patch_mean @ text_features.T) / self.temperature   # (B, B)
            logits_per_text = (text_features @ patch_mean.T) / self.temperature  # (B, B)

            # --- Soft targets based on text similarity ---
            with torch.no_grad():
                text_sim = (text_features @ text_features.T) / self.temperature # (B, B)
                text_sim = text_sim / text_sim.norm(dim=-1, keepdim=True)
                soft_targets = F.softmax(text_sim, dim=-1)  # temperature-controlled soft labels

            loss_i2t = self.soft_cross_entropy(logits_per_image, soft_targets)
            loss_t2i = self.soft_cross_entropy(logits_per_text, soft_targets.T)

            clip_loss = (loss_i2t + loss_t2i) / 2

            return seg_logits, clip_loss
        
        else:

            seg_samples = []
            for _ in range(num_samples):
                image_features, text_features = self.encode_text_image(
                    tokenized_prompts, prompts, image
                )
                seg_logits, _ = self.compute_seg_logits(image_features, text_features, B, H, W)
                seg_samples.append(seg_logits)

            seg_samples = torch.stack(seg_samples, dim=0)  # [N, B, C, H, W]

            return seg_samples
