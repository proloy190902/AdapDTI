"""
╔══════════════════════════════════════════════════════════════════════╗
║   AdapDTI: Adaptive Uncertainty-Aware Tri-Modal DTI Prediction        ║
║   Single-file implementation for the DAVIS dataset                    ║
║                                                                      ║
║   Novel contributions vs TriDTI:                                     ║
║   1. Instance-Adaptive Modality Gating                               ║
║   2. Asymmetric Interaction-Aware Cross-Attention                    ║
║   3. Evidential Uncertainty Prediction                              ║
║   4. Focal Contrastive Learning                                      ║
║   5. Gate Diversity Loss                                             ║
║                                                                      ║
║   Usage:                                                             ║
║     python adapdti.py                                                ║
╚══════════════════════════════════════════════════════════════════════╝
"""

# ── Imports ────────────────────────────────────────────────────────────
import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import Dataset, DataLoader
from torch_geometric.data import Data, Batch
from torch_geometric.nn import GINConv, GATv2Conv, global_mean_pool
from sklearn.metrics import (roc_auc_score, average_precision_score,
                              f1_score, accuracy_score)
from sklearn.model_selection import train_test_split
from rdkit import Chem
from rdkit.Chem import AllChem
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')


# ══════════════════════════════════════════════════════════════════════
# 1. FEATURE EXTRACTORS
# ══════════════════════════════════════════════════════════════════════

class DrugGIN(nn.Module):
    """2-layer Graph Isomorphism Network for drug molecular graphs."""
    def __init__(self, in_dim=79, hidden_dim=128, out_dim=128):
        super().__init__()
        self.conv1 = GINConv(nn.Sequential(
            nn.Linear(in_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        ))
        self.conv2 = GINConv(nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, out_dim)
        ))
        self.bn1 = nn.BatchNorm1d(hidden_dim)
        self.bn2 = nn.BatchNorm1d(out_dim)

    def forward(self, x, edge_index, batch):
        x = F.relu(self.bn1(self.conv1(x, edge_index)))
        x = F.relu(self.bn2(self.conv2(x, edge_index)))
        return global_mean_pool(x, batch)          # [B, out_dim]


class ProteinCNN(nn.Module):
    """Multi-scale CNN for protein amino acid sequences."""
    def __init__(self, vocab_size=25, embed_dim=64, out_dim=128):
        super().__init__()
        self.embed = nn.Embedding(vocab_size + 1, embed_dim, padding_idx=0)
        self.conv1 = self._branch(embed_dim, out_dim, 1)
        self.conv3 = self._branch(embed_dim, out_dim, 3)
        self.conv5 = self._branch(embed_dim, out_dim, 5)
        self.pool  = nn.AdaptiveMaxPool1d(1)
        self.proj  = nn.Linear(out_dim * 3, out_dim)

    def _branch(self, ic, oc, k):
        p = k // 2
        return nn.Sequential(
            nn.Conv1d(ic, oc, k, padding=p), nn.ReLU(),
            nn.Conv1d(oc, oc, k, padding=p), nn.ReLU(),
            nn.Conv1d(oc, oc, k, padding=p), nn.ReLU(),
        )

    def forward(self, x):
        e  = self.embed(x).transpose(1, 2)          # [B, embed, L]
        b1 = self.pool(self.conv1(e)).squeeze(-1)
        b3 = self.pool(self.conv3(e)).squeeze(-1)
        b5 = self.pool(self.conv5(e)).squeeze(-1)
        return self.proj(torch.cat([b1, b3, b5], dim=-1))  # [B, out_dim]


class RelationalGATv2(nn.Module):
    """2-layer GATv2 for relational subgraph encoding."""
    def __init__(self, in_dim, hidden_dim, heads=4):
        super().__init__()
        self.gat1 = GATv2Conv(in_dim, hidden_dim // heads, heads=heads, concat=True)
        self.gat2 = GATv2Conv(hidden_dim, hidden_dim, heads=1, concat=False)

    def forward(self, x, edge_index, batch):
        x = F.elu(self.gat1(x, edge_index))
        x = F.elu(self.gat2(x, edge_index))
        return global_mean_pool(x, batch)           # [B, hidden_dim]


# ══════════════════════════════════════════════════════════════════════
# 2. PROJECTION HEAD
# ══════════════════════════════════════════════════════════════════════

class ProjectionHead(nn.Module):
    """2-layer FFN with GELU → unified latent space."""
    def __init__(self, in_dim, proj_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, proj_dim), nn.GELU(),
            nn.Linear(proj_dim, proj_dim)
        )
    def forward(self, x):
        return self.net(x)


# ══════════════════════════════════════════════════════════════════════
# 3. INSTANCE-ADAPTIVE MODALITY GATING  (novel)
# ══════════════════════════════════════════════════════════════════════

class InstanceAdaptiveGating(nn.Module):
    """
    Uses BOTH drug & protein context to compute per-pair modality weights.
    TriDTI uses global soft attention (same weights for all pairs).
    AdapDTI computes weights conditioned on the specific pair.
    """
    def __init__(self, seq_dim, num_modalities=3):
        super().__init__()
        self.gate_net = nn.Sequential(
            nn.Linear(seq_dim * 2, seq_dim), nn.Tanh(),
            nn.Linear(seq_dim, num_modalities)
        )

    def forward(self, drug_seq, prot_seq, drug_mods, prot_mods):
        """
        drug_seq, prot_seq : [B, seq_dim]  (sequence embeddings)
        drug_mods, prot_mods : list of 3 × [B, D]
        """
        ctx     = torch.cat([drug_seq, prot_seq], dim=-1)  # [B, seq_dim*2]
        weights = F.softmax(self.gate_net(ctx), dim=-1)     # [B, 3]

        d_stack  = torch.stack(drug_mods, dim=1)            # [B, 3, D]
        p_stack  = torch.stack(prot_mods, dim=1)
        d_fused  = (weights.unsqueeze(-1) * d_stack).sum(1) # [B, D]
        p_fused  = (weights.unsqueeze(-1) * p_stack).sum(1)
        return d_fused, p_fused, weights


# ══════════════════════════════════════════════════════════════════════
# 4. ASYMMETRIC CROSS-ATTENTION  (novel)
# ══════════════════════════════════════════════════════════════════════

class AsymmetricCrossAttention(nn.Module):
    """
    Asymmetric attention with learnable directional biases.
    Drug → Protein: drug looks for binding pocket in protein.
    Protein → Drug: protein recognizes pharmacophore features.
    TriDTI uses identical symmetric cross-attention in both directions.
    """
    def __init__(self, dim, num_heads=8):
        super().__init__()
        self.nh       = num_heads
        self.hd       = dim // num_heads
        self.scale    = self.hd ** -0.5

        # Drug → Protein
        self.Wq_d  = nn.Linear(dim, dim)
        self.Wk_p  = nn.Linear(dim, dim)
        self.Wv_p  = nn.Linear(dim, dim)
        self.out_d = nn.Sequential(nn.Linear(dim, dim), nn.GELU())

        # Protein → Drug
        self.Wq_p  = nn.Linear(dim, dim)
        self.Wk_d  = nn.Linear(dim, dim)
        self.Wv_d  = nn.Linear(dim, dim)
        self.out_p = nn.Sequential(nn.Linear(dim, dim), nn.GELU())

        # Learnable asymmetric bias (key novelty)
        self.bias_d2p = nn.Parameter(torch.zeros(1, num_heads, 1, 1))
        self.bias_p2d = nn.Parameter(torch.zeros(1, num_heads, 1, 1))

        self.norm_d = nn.LayerNorm(dim)
        self.norm_p = nn.LayerNorm(dim)
        self.ffn_d  = nn.Sequential(nn.Linear(dim, dim*2), nn.GELU(), nn.Linear(dim*2, dim))
        self.ffn_p  = nn.Sequential(nn.Linear(dim, dim*2), nn.GELU(), nn.Linear(dim*2, dim))

    def _reshape(self, x):
        B, d = x.shape
        return x.unsqueeze(1).view(B, 1, self.nh, self.hd).transpose(1, 2)

    def forward(self, drug_emb, prot_emb):
        B = drug_emb.shape[0]

        # Drug → Protein
        Q_d    = self._reshape(self.Wq_d(drug_emb))
        K_p    = self._reshape(self.Wk_p(prot_emb))
        V_p    = self._reshape(self.Wv_p(prot_emb))
        attn_d = F.softmax((Q_d @ K_p.transpose(-2,-1)) * self.scale + self.bias_d2p, dim=-1)
        ctx_d  = (attn_d @ V_p).transpose(1,2).reshape(B, -1)
        drug_out = drug_emb + self.ffn_d(self.norm_d(self.out_d(ctx_d)))

        # Protein → Drug
        Q_p    = self._reshape(self.Wq_p(prot_emb))
        K_d    = self._reshape(self.Wk_d(drug_emb))
        V_d    = self._reshape(self.Wv_d(drug_emb))
        attn_p = F.softmax((Q_p @ K_d.transpose(-2,-1)) * self.scale + self.bias_p2d, dim=-1)
        ctx_p  = (attn_p @ V_d).transpose(1,2).reshape(B, -1)
        prot_out = prot_emb + self.ffn_p(self.norm_p(self.out_p(ctx_p)))

        return drug_out, prot_out


# ══════════════════════════════════════════════════════════════════════
# 5. EVIDENTIAL UNCERTAINTY HEAD  (novel)
# ══════════════════════════════════════════════════════════════════════

class EvidentialHead(nn.Module):
    """
    Predicts Dirichlet parameters → probability + uncertainty.
    TriDTI only outputs a single probability (no uncertainty).
    AdapDTI outputs both P(interaction) and epistemic uncertainty.
    """
    def __init__(self, in_dim, hidden_dim=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim//2), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(hidden_dim//2, 2)
        )

    def forward(self, x):
        evidence    = F.softplus(self.net(x))       # always positive
        alpha       = evidence + 1.0                # Dirichlet params
        S           = alpha.sum(-1, keepdim=True)
        prob        = alpha[:, 1:2] / S             # P(interaction)
        uncertainty = 2.0 / S                       # epistemic uncertainty
        return prob, uncertainty, alpha


# ══════════════════════════════════════════════════════════════════════
# 6. FULL AdapDTI MODEL
# ══════════════════════════════════════════════════════════════════════

class AdapDTI(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        P  = cfg['proj_dim']
        DS = cfg['drug_struct_dim']
        PS = cfg['prot_struct_dim']
        DQ = cfg['drug_seq_dim']
        PQ = cfg['prot_seq_dim']
        DR = cfg['drug_rel_dim']
        PR = cfg['prot_rel_dim']
        NH = cfg.get('num_heads', 8)

        # Feature extractors
        self.drug_gin = DrugGIN(79, DS, DS)
        self.prot_cnn = ProteinCNN(25, 64, PS)
        self.drug_gat = RelationalGATv2(DQ, DR)
        self.prot_gat = RelationalGATv2(PQ, PR)

        # Projection heads → unified dim P
        self.proj_ds = ProjectionHead(DS, P)
        self.proj_dq = ProjectionHead(DQ, P)
        self.proj_dr = ProjectionHead(DR, P)
        self.proj_ps = ProjectionHead(PS, P)
        self.proj_pq = ProjectionHead(PQ, P)
        self.proj_pr = ProjectionHead(PR, P)

        # Novel modules
        self.gating     = InstanceAdaptiveGating(P, num_modalities=3)
        self.cross_attn = AsymmetricCrossAttention(P, NH)
        self.evid_head  = EvidentialHead(P * 2)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self,
                drug_x, drug_edge, drug_batch,
                prot_tokens,
                drug_seq_emb, prot_seq_emb,
                drug_rel_x, drug_rel_edge, drug_rel_batch,
                prot_rel_x, prot_rel_edge, prot_rel_batch):

        # ── Step 1: Feature Extraction ────────────────────────────────
        zds = self.drug_gin(drug_x, drug_edge, drug_batch)
        zps = self.prot_cnn(prot_tokens)
        zdr = self.drug_gat(drug_rel_x, drug_rel_edge, drug_rel_batch)
        zpr = self.prot_gat(prot_rel_x, prot_rel_edge, prot_rel_batch)
        zdq = drug_seq_emb
        zpq = prot_seq_emb

        # ── Step 2: Projection → unified space ────────────────────────
        pds = self.proj_ds(zds);  pdq = self.proj_dq(zdq);  pdr = self.proj_dr(zdr)
        pps = self.proj_ps(zps);  ppq = self.proj_pq(zpq);  ppr = self.proj_pr(zpr)

        # ── Step 3: Instance-Adaptive Gating ──────────────────────────
        d_fused, p_fused, gate_w = self.gating(
            pdq, ppq,
            [pds, pdq, pdr],
            [pps, ppq, ppr]
        )

        # ── Step 4: Asymmetric Cross-Attention ────────────────────────
        d_final, p_final = self.cross_attn(d_fused, p_fused)

        # ── Step 5: Evidential Prediction ─────────────────────────────
        combined = torch.cat([d_final, p_final], dim=-1)
        prob, uncertainty, alpha = self.evid_head(combined)

        return prob, uncertainty, alpha, gate_w, \
               [pds, pdq, pdr], [pps, ppq, ppr]


# ══════════════════════════════════════════════════════════════════════
# 7. LOSS FUNCTIONS
# ══════════════════════════════════════════════════════════════════════

class EvidentialLoss(nn.Module):
    """Dirichlet-based loss for uncertainty-aware prediction."""
    def __init__(self, lambda_reg=0.01):
        super().__init__()
        self.lam = lambda_reg

    def forward(self, alpha, labels):
        S   = alpha.sum(-1)
        y   = F.one_hot(labels, 2).float()
        nll = (y * (torch.digamma(S.unsqueeze(1)) - torch.digamma(alpha))).sum(-1)
        a_t = y + (1-y) * alpha
        kl  = self._kl(a_t, torch.ones_like(a_t))
        return (nll + self.lam * kl).mean()

    def _kl(self, a, b):
        sa = a.sum(-1); sb = b.sum(-1)
        return (torch.lgamma(sa) - torch.lgamma(sb)
                - torch.lgamma(a).sum(-1) + torch.lgamma(b).sum(-1)
                + ((a-b)*(torch.digamma(a)-torch.digamma(sa).unsqueeze(1))).sum(-1))


class FocalContrastiveLoss(nn.Module):
    """
    Focal weighting on hard negatives for imbalanced datasets.
    Standard contrastive treats all negatives equally.
    """
    def __init__(self, temperature=0.1, gamma=2.0):
        super().__init__()
        self.tau = temperature
        self.gamma = gamma

    def forward(self, z1, z2):
        z1 = F.normalize(z1, dim=-1)
        z2 = F.normalize(z2, dim=-1)
        sim   = torch.mm(z1, z2.T) / self.tau      # [B, B]
        pos   = torch.diagonal(sim)
        neg_p = F.softmax(sim, dim=-1)
        fw    = (1.0 - neg_p.diagonal()).pow(self.gamma)
        l12   = -(fw * (pos - torch.logsumexp(sim,   dim=-1))).mean()
        l21   = -(fw * (pos - torch.logsumexp(sim.T, dim=-1))).mean()
        return (l12 + l21) / 2.0


class GateDiversityLoss(nn.Module):
    """Prevents adaptive gate from collapsing to one modality."""
    def forward(self, gate_weights):
        mean_w  = gate_weights.mean(0)
        entropy = -(mean_w * (mean_w + 1e-8).log()).sum()
        return -entropy     # maximize entropy = minimize this


class AdapDTILoss(nn.Module):
    """Combined loss: Evidential + Focal Contrastive + Gate Diversity."""
    def __init__(self, lc=1e-4, lg=1e-3, tau=0.1, gamma=2.0, evid_reg=0.01):
        super().__init__()
        self.evid  = EvidentialLoss(evid_reg)
        self.focal = FocalContrastiveLoss(tau, gamma)
        self.gate  = GateDiversityLoss()
        self.lc = lc;  self.lg = lg

    def forward(self, alpha, labels, gate_w, d_mods, p_mods):
        L_evid = self.evid(alpha, labels)
        L_cont = (self.focal(d_mods[1], d_mods[0]) +
                  self.focal(d_mods[1], d_mods[2]) +
                  self.focal(p_mods[1], p_mods[0]) +
                  self.focal(p_mods[1], p_mods[2])) / 4.0
        L_gate = self.gate(gate_w)
        total  = L_evid + self.lc * L_cont + self.lg * L_gate
        return total, {
            'evidential':    L_evid.item(),
            'contrastive':   L_cont.item(),
            'gate_diversity':L_gate.item(),
            'total':         total.item()
        }


# ══════════════════════════════════════════════════════════════════════
# 8. DATA UTILITIES
# ══════════════════════════════════════════════════════════════════════

AMINO_ACIDS = 'ACDEFGHIKLMNPQRSTVWYBXZJUO'
AA2IDX      = {aa: i+1 for i, aa in enumerate(AMINO_ACIDS)}

def encode_protein(seq, max_len=1200):
    t = [AA2IDX.get(a, 0) for a in seq[:max_len]]
    return t + [0] * (max_len - len(t))

def atom_features(atom):
    def oh(x, lst): return [int(x == v) for v in lst]
    f = (oh(atom.GetAtomicNum(), list(range(1,119))) +
         oh(atom.GetDegree(), [0,1,2,3,4,5,6,7,8,9,10]) +
         oh(atom.GetTotalNumHs(), [0,1,2,3,4]) +
         oh(atom.GetImplicitValence(), [0,1,2,3,4,5]) +
         [int(atom.GetIsAromatic())])
    f = f[:79];  f += [0]*(79-len(f))
    return f

def smiles_to_graph(smi):
    mol = Chem.MolFromSmiles(smi)
    if mol is None: return None
    x  = torch.tensor([atom_features(a) for a in mol.GetAtoms()], dtype=torch.float)
    edges = [[b.GetBeginAtomIdx(), b.GetEndAtomIdx()] for b in mol.GetBonds()]
    edges += [[j,i] for i,j in edges]
    ei = torch.tensor(edges, dtype=torch.long).T if edges else torch.zeros((2,0), dtype=torch.long)
    return Data(x=x, edge_index=ei)

def get_morgan_fp(smi, n_bits=1024):
    mol = Chem.MolFromSmiles(smi)
    if mol is None: return np.zeros(n_bits)
    from rdkit.Chem import rdFingerprintGenerator
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=n_bits)
    fp  = gen.GetFingerprint(mol)
    return np.array(fp)


class DAVISDataset(Dataset):
    def __init__(self, df, max_len=1200):
        self.df      = df.reset_index(drop=True)
        self.max_len = max_len

        print("  Building molecular graphs...")
        self.graph_cache = {}
        for smi in df['SMILES'].unique():
            g = smiles_to_graph(smi)
            if g: self.graph_cache[smi] = g

        print("  Encoding protein sequences...")
        self.prot_cache = {}
        for seq in df['Target Sequence'].unique():
            self.prot_cache[seq] = torch.tensor(encode_protein(seq, max_len), dtype=torch.long)

        pos = int(df['Label'].sum());  neg = len(df) - pos
        print(f"  Ready: {len(df)} pairs | Pos={pos} | Neg={neg}")

    def __len__(self):   return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        return {
            'drug_graph':  self.graph_cache.get(row['SMILES']),
            'prot_tokens': self.prot_cache[row['Target Sequence']],
            'smiles':      row['SMILES'],
            'seq':         row['Target Sequence'],
            'label':       torch.tensor(int(row['Label']), dtype=torch.long),
        }


def collate_fn(batch):
    graphs  = [b['drug_graph'] for b in batch if b['drug_graph'] is not None]
    d_batch = Batch.from_data_list(graphs)
    return {
        'drug_x':      d_batch.x,
        'drug_edge':   d_batch.edge_index,
        'drug_batch':  d_batch.batch,
        'prot_tokens': torch.stack([b['prot_tokens'] for b in batch]),
        'smiles_list': [b['smiles'] for b in batch],
        'seq_list':    [b['seq']    for b in batch],
        'labels':      torch.stack([b['label'] for b in batch]),
    }


# ══════════════════════════════════════════════════════════════════════
# 9. LIGHTWEIGHT SEQUENTIAL ENCODERS (Morgan FP + multi-scale CNN)
# ══════════════════════════════════════════════════════════════════════

class MorganDrugEncoder(nn.Module):
    """Morgan fingerprint → 768-dim  (ChemBERTa proxy)."""
    def __init__(self, fp_dim=1024, out_dim=768):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(fp_dim, 512), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(512, out_dim)
        )
    def forward(self, x): return self.net(x)


class ProteinSeqEncoder(nn.Module):
    """
    Embedding + Multi-scale CNN -> 1280-dim (ESM2 proxy).
    CNN used instead of LSTM to avoid CUDA kernel compatibility issues.
    """
    def __init__(self, vocab_size=26, embed_dim=128, out_dim=1280):
        super().__init__()
        mid = out_dim // 4
        self.embed = nn.Embedding(vocab_size+1, embed_dim, padding_idx=0)
        self.conv1 = nn.Sequential(
            nn.Conv1d(embed_dim, mid, 3, padding=1), nn.GELU(),
            nn.Conv1d(mid, mid, 3, padding=1), nn.GELU(),
        )
        self.conv2 = nn.Sequential(
            nn.Conv1d(embed_dim, mid, 7, padding=3), nn.GELU(),
            nn.Conv1d(mid, mid, 7, padding=3), nn.GELU(),
        )
        self.conv3 = nn.Sequential(
            nn.Conv1d(embed_dim, mid, 11, padding=5), nn.GELU(),
            nn.Conv1d(mid, mid, 11, padding=5), nn.GELU(),
        )
        self.conv4 = nn.Sequential(
            nn.Conv1d(embed_dim, mid, 1), nn.GELU(),
            nn.Conv1d(mid, mid, 1), nn.GELU(),
        )
        self.pool = nn.AdaptiveMaxPool1d(1)
        self.proj = nn.Sequential(
            nn.Linear(out_dim, out_dim), nn.GELU(), nn.Dropout(0.1)
        )

    def forward(self, tokens):
        e  = self.embed(tokens).transpose(1, 2)    # [B, embed, L]
        b1 = self.pool(self.conv1(e)).squeeze(-1)
        b2 = self.pool(self.conv2(e)).squeeze(-1)
        b3 = self.pool(self.conv3(e)).squeeze(-1)
        b4 = self.pool(self.conv4(e)).squeeze(-1)
        return self.proj(torch.cat([b1, b2, b3, b4], dim=-1))  # [B, out_dim]


# ══════════════════════════════════════════════════════════════════════
# 10. RELATIONAL SUBGRAPH BUILDER (simplified)
# ══════════════════════════════════════════════════════════════════════

def build_relational(seq_embs, device):
    """
    Simplified relational: each entity → self-loop node graph.
    Replace with cosine-similarity subgraphs for full implementation.
    """
    B          = seq_embs.shape[0]
    edge_index = torch.stack([torch.arange(B), torch.arange(B)], 0).to(device)
    batch_idx  = torch.arange(B).to(device)
    return seq_embs, edge_index, batch_idx


# ══════════════════════════════════════════════════════════════════════
# 11. TRAINER
# ══════════════════════════════════════════════════════════════════════

def _safe_device():
    """
    Safely detect CUDA availability.
    Falls back to CPU if the CUDA kernel is incompatible with the current GPU.
    """
    if not torch.cuda.is_available():
        return 'cpu'
    try:
        t = torch.zeros(1).cuda()
        _ = t + 1
        return 'cuda'
    except RuntimeError:
        print("  CUDA kernel incompatible with this GPU — falling back to CPU.")
        print("  To fix: reinstall PyTorch matching your CUDA version.")
        print("       Visit: https://pytorch.org/get-started/locally/")
        return 'cpu'


class AdapDTITrainer:
    def __init__(self, cfg, device=None):
        self.cfg    = cfg
        if device:
            self.device = device
        elif cfg.get('device'):
            self.device = cfg['device']
        else:
            self.device = _safe_device()
        print(f"\n  Device: {self.device}")

        self.model        = AdapDTI(cfg['model']).to(self.device)
        self.drug_encoder = MorganDrugEncoder(cfg['morgan_dim'],
                                              cfg['model']['drug_seq_dim']).to(self.device)
        self.prot_encoder = ProteinSeqEncoder(out_dim=cfg['model']['prot_seq_dim']).to(self.device)
        self.criterion    = AdapDTILoss(cfg['lambda_contrast'], cfg['lambda_gate'],
                                        cfg['temperature'], cfg['focal_gamma']).to(self.device)

        all_params = (list(self.model.parameters()) +
                      list(self.drug_encoder.parameters()) +
                      list(self.prot_encoder.parameters()))
        self.opt  = AdamW(all_params, lr=cfg['lr'], weight_decay=cfg['weight_decay'])
        self.sched = CosineAnnealingLR(self.opt, T_max=cfg['epochs'])

        self.morgan_cache = {}
        self.best_auroc   = 0.0
        self.history      = []

    def _morgan(self, smiles_list):
        fps = []
        for smi in smiles_list:
            if smi not in self.morgan_cache:
                self.morgan_cache[smi] = get_morgan_fp(smi, self.cfg['morgan_dim'])
            fps.append(self.morgan_cache[smi])
        return torch.tensor(np.array(fps), dtype=torch.float).to(self.device)

    def _forward(self, batch):
        dx    = batch['drug_x'].to(self.device)
        de    = batch['drug_edge'].to(self.device)
        db    = batch['drug_batch'].to(self.device)
        pt    = batch['prot_tokens'].to(self.device)
        lab   = batch['labels'].to(self.device)

        dseq  = self.drug_encoder(self._morgan(batch['smiles_list']))
        pseq  = self.prot_encoder(pt)

        dr_x, dr_e, dr_b = build_relational(dseq, self.device)
        pr_x, pr_e, pr_b = build_relational(pseq, self.device)

        prob, unc, alpha, gw, dm, pm = self.model(
            dx, de, db, pt, dseq, pseq,
            dr_x, dr_e, dr_b,
            pr_x, pr_e, pr_b
        )
        return prob, unc, alpha, gw, dm, pm, lab

    def _metrics(self, probs, labels):
        preds = (probs >= 0.5).astype(int)
        return {
            'auroc':    roc_auc_score(labels, probs),
            'auprc':    average_precision_score(labels, probs),
            'f1':       f1_score(labels, preds, zero_division=0),
            'accuracy': accuracy_score(labels, preds),
        }

    def train_epoch(self, loader):
        self.model.train(); self.drug_encoder.train(); self.prot_encoder.train()
        tot_loss, all_p, all_l = 0., [], []

        for batch in tqdm(loader, desc='  Train', leave=False):
            self.opt.zero_grad()
            prob, _, alpha, gw, dm, pm, lab = self._forward(batch)
            loss, _ = self.criterion(alpha, lab, gw, dm, pm)
            loss.backward()
            nn.utils.clip_grad_norm_(
                list(self.model.parameters()) +
                list(self.drug_encoder.parameters()) +
                list(self.prot_encoder.parameters()), 1.0)
            self.opt.step()
            tot_loss += loss.item()
            all_p.append(prob.detach().cpu()); all_l.append(lab.cpu())

        p = torch.cat(all_p).numpy().flatten()
        l = torch.cat(all_l).numpy()
        m = self._metrics(p, l);  m['loss'] = tot_loss / len(loader)
        return m

    @torch.no_grad()
    def eval_epoch(self, loader):
        self.model.eval(); self.drug_encoder.eval(); self.prot_encoder.eval()
        tot_loss, all_p, all_l, all_u = 0., [], [], []

        for batch in tqdm(loader, desc='  Val  ', leave=False):
            prob, unc, alpha, gw, dm, pm, lab = self._forward(batch)
            loss, _ = self.criterion(alpha, lab, gw, dm, pm)
            tot_loss += loss.item()
            all_p.append(prob.cpu()); all_l.append(lab.cpu()); all_u.append(unc.cpu())

        p = torch.cat(all_p).numpy().flatten()
        l = torch.cat(all_l).numpy()
        u = torch.cat(all_u).numpy().flatten()
        m = self._metrics(p, l)
        m['loss'] = tot_loss / len(loader)
        m['mean_uncertainty'] = float(u.mean())
        return m

    def train(self, train_loader, val_loader, save_dir='checkpoints'):
        os.makedirs(save_dir, exist_ok=True)
        print(f"\n{'='*62}")
        print(f"  AdapDTI Training  —  {self.cfg['epochs']} epochs")
        print(f"{'='*62}\n")

        for epoch in range(1, self.cfg['epochs'] + 1):
            tr = self.train_epoch(train_loader)
            va = self.eval_epoch(val_loader)
            self.sched.step()

            row = {'epoch': epoch}
            row.update({f'train_{k}': v for k, v in tr.items()})
            row.update({f'val_{k}':   v for k, v in va.items()})
            self.history.append(row)

            print(f"  Ep {epoch:3d}/{self.cfg['epochs']} | "
                  f"Loss {tr['loss']:.4f} | "
                  f"Tr AUROC {tr['auroc']:.4f} | "
                  f"Va AUROC {va['auroc']:.4f} | "
                  f"Va AUPRC {va['auprc']:.4f} | "
                  f"Va F1 {va['f1']:.4f} | "
                  f"Uncert {va['mean_uncertainty']:.4f}")

            if va['auroc'] > self.best_auroc:
                self.best_auroc = va['auroc']
                torch.save({
                    'epoch': epoch,
                    'model': self.model.state_dict(),
                    'drug_enc': self.drug_encoder.state_dict(),
                    'prot_enc': self.prot_encoder.state_dict(),
                    'val_metrics': va, 'config': self.cfg,
                }, os.path.join(save_dir, 'best_model.pt'))
                print(f"  Best model saved  (AUROC = {self.best_auroc:.4f})")

        pd.DataFrame(self.history).to_csv(
            os.path.join(save_dir, 'training_history.csv'), index=False)
        print(f"\n  Training complete!  Best Val AUROC = {self.best_auroc:.4f}")
        return self.history


# ══════════════════════════════════════════════════════════════════════
# 12. CONFIG & MAIN
# ══════════════════════════════════════════════════════════════════════

CONFIG = {
    'model': {
        'proj_dim':        128,
        'drug_struct_dim': 128,
        'prot_struct_dim': 128,
        'drug_seq_dim':    768,    # MorganDrugEncoder output
        'prot_seq_dim':   1280,    # ProteinSeqEncoder output
        'drug_rel_dim':    128,
        'prot_rel_dim':    128,
        'num_heads':         8,
    },
    'morgan_dim':        1024,
    'epochs':             100,
    'batch_size':          16,
    'lr':                5e-4,
    'weight_decay':      1e-4,
    'val_ratio':          0.1,
    'lambda_contrast':   1e-4,
    'lambda_gate':       1e-3,
    'temperature':        0.1,
    'focal_gamma':        2.0,
    # Place the DAVIS 5-fold CSVs under data/ (see README → Dataset).
    'train_path':  'data/DAVIS_5fold/fold0/train.csv',
    'valid_path':  'data/DAVIS_5fold/fold0/valid.csv',
    'test_path':   'data/DAVIS_5fold/fold0/test.csv',
    'save_dir':    'checkpoints',
    'num_workers':     0,
    'random_state':   42,
    # Set 'cpu' if CUDA kernel errors persist.
    # 'device': 'cpu',
}


def main():
    print("\nAdapDTI — Adaptive Uncertainty-Aware DTI Prediction\n")

    # ── Load fold0 splits directly ─────────────────────────────────────
    print("Loading DAVIS fold0 dataset...")
    train_df = pd.read_csv(CONFIG['train_path'])
    val_df   = pd.read_csv(CONFIG['valid_path'])
    test_df  = pd.read_csv(CONFIG['test_path'])

    print(f"  Train : {len(train_df):5d} | Pos={int(train_df['Label'].sum())} | Neg={(train_df['Label']==0).sum()}")
    print(f"  Valid : {len(val_df):5d}   | Pos={int(val_df['Label'].sum())}   | Neg={(val_df['Label']==0).sum()}")
    print(f"  Test  : {len(test_df):5d}  | Pos={int(test_df['Label'].sum())}  | Neg={(test_df['Label']==0).sum()}")

    # ── Build datasets ─────────────────────────────────────────────────
    print("\nBuilding datasets...")
    train_ds = DAVISDataset(train_df)
    val_ds   = DAVISDataset(val_df)
    test_ds  = DAVISDataset(test_df)

    train_loader = DataLoader(train_ds, batch_size=CONFIG['batch_size'],
                              shuffle=True,  collate_fn=collate_fn,
                              num_workers=CONFIG['num_workers'], drop_last=True)
    val_loader   = DataLoader(val_ds,   batch_size=CONFIG['batch_size'],
                              shuffle=False, collate_fn=collate_fn,
                              num_workers=CONFIG['num_workers'])
    test_loader  = DataLoader(test_ds,  batch_size=CONFIG['batch_size'],
                              shuffle=False, collate_fn=collate_fn,
                              num_workers=CONFIG['num_workers'])

    # ── Train ──────────────────────────────────────────────────────────
    trainer = AdapDTITrainer(CONFIG)

    total_params = (sum(p.numel() for p in trainer.model.parameters()) +
                    sum(p.numel() for p in trainer.drug_encoder.parameters()) +
                    sum(p.numel() for p in trainer.prot_encoder.parameters()))
    print(f"\n  Total trainable parameters: {total_params:,}")

    history = trainer.train(train_loader, val_loader, CONFIG['save_dir'])

    # ── Final test evaluation ──────────────────────────────────────────
    print("\nEvaluating on test set...")
    ckpt = torch.load(os.path.join(CONFIG['save_dir'], 'best_model.pt'),
                      map_location=trainer.device)
    trainer.model.load_state_dict(ckpt['model'])
    trainer.drug_encoder.load_state_dict(ckpt['drug_enc'])
    trainer.prot_encoder.load_state_dict(ckpt['prot_enc'])

    test_m = trainer.eval_epoch(test_loader)
    print(f"\n  ── Test Results ──")
    print(f"  AUROC    : {test_m['auroc']:.4f}")
    print(f"  AUPRC    : {test_m['auprc']:.4f}")
    print(f"  F1       : {test_m['f1']:.4f}")
    print(f"  Accuracy : {test_m['accuracy']:.4f}")
    print(f"  Uncertainty (mean): {test_m['mean_uncertainty']:.4f}")

    return history, test_m


if __name__ == '__main__':
    main()
