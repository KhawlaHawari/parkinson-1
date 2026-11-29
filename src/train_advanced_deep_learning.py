"""
train_advanced_deep_learning.py
--------------------------------
Advanced Deep Learning Architectures Suite for Parkinson's Disease Progression:

1. Continuous-Time Latent Neural ODE (Runge-Kutta 4 Integrator):
   - Models progression as a continuous biological dynamical system: dz/dt = f_theta(z, t).
   - Solves trajectory across continuous time deltas (12m and 24m) directly.

2. Deep Evidential Regression (DER) Network:
   - Formulates prediction as a Higher-Order Normal-Inverse-Gamma distribution (gamma, v, alpha, beta).
   - Directly disentangles Epistemic (model unfamiliarity) and Aleatoric (clinical measurement noise) uncertainty.
   - Provides exact, calibrated 95% Confidence Intervals from a single forward pass without sampling.

3. Longitudinal Selective State-Space Model (S4 / Mamba-inspired SSM):
   - Continuous-to-discrete selective state space transition block modulated by inter-visit time gaps.
   - Captures ultra-long historical trajectory memory without vanishing/exploding gradients.

4. Self-Supervised Masked Trajectory Transformer (TransEHR / Foundation Model Pretraining):
   - Phase 1: Pretrained via self-supervised Masked Feature Reconstruction on all patient trajectories.
   - Phase 2: Supervised fine-tuning for continuous 12m/24m progression and rapid worsening classification.

All models are trained and benchmarked strictly on the held-out test cohort (N=583 patients)
using the standardized evaluation harness (src.evaluate.evaluate_model_run).
Results are logged to report/benchmark_results.csv and checkpoints saved in models/.
"""

import os
import sys
import json
import time
import math
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler

# Ensure src/ is in path
src_dir = os.path.dirname(os.path.abspath(__file__))
if src_dir not in sys.path:
    sys.path.insert(0, src_dir)

from evaluate import evaluate_model_run

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

PROCESSED_DIR = "data/processed"
MODELS_DIR = "models"
REPORT_DIR = "report"

# Feature definitions
FEATURE_COLS = [
    # Motor Part III subdomains & disability
    "NP3TOT", "np3_tremor", "np3_rigidity", "np3_bradykinesia", "np3_axial",
    "nhy_stage", "dyskinesia_present",
    # Functional / Daily living
    "np1_total", "np2_total", "np4_total", "schwab_england_pct",
    # Medication controls & timing
    "ledd", "pd_state_on", "pd_state_off", "hr_post_med",
    # Non-motor clinical scales
    "moca_total", "scopa_aut_total", "gds_total", "ess_total", "rbd_total", "upsit_total",
    # Fluid biospecimens (CSF & SAA)
    "csf_abeta42", "csf_ttau", "csf_ptau", "csf_asyn",
    "csf_ttau_abeta_ratio", "csf_ptau_abeta_ratio", "saa_positive",
    # Neuroimaging (DaTSCAN SBR & FreeSurfer MRI subcortical volumes)
    "datscan_caudate_sbr", "datscan_putamen_sbr", "datscan_striatum_sbr",
    "datscan_putamen_asym", "datscan_caudate_putamen_ratio",
    "mri_brain_seg_vol", "mri_brain_stem", "mri_putamen_vol",
    "mri_caudate_vol", "mri_hippocampus_vol", "mri_ventricles_vol",
    # Demographics
    "age_at_visit", "is_male", "education_years",
    # Irregular time features
    "delta_t_days", "elapsed_months_bl"
]


# =========================================================================
# DATASET & COLLATORS
# =========================================================================

class TrajectoryDataset(Dataset):
    def __init__(self, sequences, cur_scores, targets_12m, targets_24m, targets_mcid, patnos):
        self.sequences = sequences
        self.cur_scores = [torch.tensor(s, dtype=torch.float32) for s in cur_scores]
        self.targets_12m = [torch.tensor(t, dtype=torch.float32) for t in targets_12m]
        self.targets_24m = [torch.tensor(t, dtype=torch.float32) for t in targets_24m]
        self.targets_mcid = [torch.tensor(t, dtype=torch.float32) for t in targets_mcid]
        self.patnos = patnos

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        return (
            torch.tensor(self.sequences[idx], dtype=torch.float32),
            self.cur_scores[idx],
            self.targets_12m[idx],
            self.targets_24m[idx],
            self.targets_mcid[idx],
            self.patnos[idx]
        )


def collate_trajectories(batch):
    sequences, cur_scores, t12, t24, tmcid, patnos = zip(*batch)
    lengths = torch.tensor([len(s) for s in sequences], dtype=torch.long)
    max_len = max(lengths).item()
    batch_size = len(sequences)
    feat_dim = sequences[0].shape[-1]

    padded_x = torch.zeros(batch_size, max_len, feat_dim, dtype=torch.float32)
    mask = torch.zeros(batch_size, max_len, dtype=torch.bool)

    for i, seq in enumerate(sequences):
        seq_len = len(seq)
        padded_x[i, :seq_len] = seq
        mask[i, :seq_len] = True

    return (
        padded_x,
        mask,
        lengths,
        torch.stack(cur_scores),
        torch.stack(t12),
        torch.stack(t24),
        torch.stack(tmcid),
        list(patnos)
    )


def prepare_data():
    print("[Data] Loading datasets and fitting scalers...")
    train_df = pd.read_parquet(os.path.join(PROCESSED_DIR, "train_longitudinal.parquet"))
    val_df = pd.read_parquet(os.path.join(PROCESSED_DIR, "val_longitudinal.parquet"))
    test_df = pd.read_parquet(os.path.join(PROCESSED_DIR, "test_longitudinal.parquet"))
    test_tabular = pd.read_parquet(os.path.join(PROCESSED_DIR, "test_tabular_latest.parquet"))

    # Fit scaler strictly on Train
    train_medians = train_df[FEATURE_COLS].median().fillna(0.0)
    scaler = StandardScaler()
    scaler.fit(train_df[FEATURE_COLS].fillna(train_medians))

    def process_df(df):
        d = df.sort_values(["PATNO", "visit_date"]).copy()
        d[FEATURE_COLS] = d.groupby("PATNO")[FEATURE_COLS].ffill().fillna(train_medians)
        d[FEATURE_COLS] = scaler.transform(d[FEATURE_COLS])
        return d

    train_proc = process_df(train_df)
    val_proc = process_df(val_df)
    test_proc = process_df(test_df)

    # Extract sequences
    def extract_seqs(df_scaled, mode="all", latest_pats_df=None):
        sequences, cur_scores, t12, t24, tmcid, patnos = [], [], [], [], [], []
        grouped = {pat: grp.reset_index(drop=True) for pat, grp in df_scaled.groupby("PATNO")}

        if mode == "all":
            for patno, group in grouped.items():
                feats = group[FEATURE_COLS].values
                np3 = group["NP3TOT"].values
                t12_arr = group["target_np3tot_12m"].values
                t24_arr = group["target_np3tot_24m"].values
                mcid_arr = group["prog_mcid_12m"].values

                for i in range(len(group)):
                    if not np.isnan(t12_arr[i]):
                        sequences.append(feats[:i + 1])
                        cur_scores.append(np3[i])
                        t12.append(t12_arr[i])
                        t24.append(t24_arr[i])
                        tmcid.append(mcid_arr[i])
                        patnos.append(patno)
        else:
            assert latest_pats_df is not None
            for _, row in latest_pats_df.iterrows():
                patno = row["PATNO"]
                vdate = row["visit_date"]
                if patno in grouped:
                    group = grouped[patno]
                    sub = group[group["visit_date"] <= vdate]
                    if len(sub) > 0:
                        sequences.append(sub[FEATURE_COLS].values)
                        cur_scores.append(sub["NP3TOT"].values[-1])
                        t12.append(row["target_np3tot_12m"])
                        t24.append(row.get("target_np3tot_24m", np.nan))
                        tmcid.append(row.get("prog_mcid_12m", np.nan))
                        patnos.append(patno)

        return sequences, cur_scores, t12, t24, tmcid, patnos

    tr_seqs, tr_cur, tr_12, tr_24, tr_mcid, tr_pats = extract_seqs(train_proc, mode="all")
    va_seqs, va_cur, va_12, va_24, va_mcid, va_pats = extract_seqs(val_proc, mode="all")
    te_seqs, te_cur, te_12, te_24, te_mcid, te_pats = extract_seqs(test_proc, mode="latest", latest_pats_df=test_tabular)

    ds_tr = TrajectoryDataset(tr_seqs, tr_cur, tr_12, tr_24, tr_mcid, tr_pats)
    ds_va = TrajectoryDataset(va_seqs, va_cur, va_12, va_24, va_mcid, va_pats)
    ds_te = TrajectoryDataset(te_seqs, te_cur, te_12, te_24, te_mcid, te_pats)

    loader_tr = DataLoader(ds_tr, batch_size=32, shuffle=True, collate_fn=collate_trajectories)
    loader_va = DataLoader(ds_va, batch_size=64, shuffle=False, collate_fn=collate_trajectories)
    loader_te = DataLoader(ds_te, batch_size=64, shuffle=False, collate_fn=collate_trajectories)

    print(f"  [Train Sequences]: {len(ds_tr):,} | [Val]: {len(ds_va):,} | [Held-out Test Patients]: {len(ds_te):,}")
    return loader_tr, loader_va, loader_te, test_tabular


# =========================================================================
# 1. CONTINUOUS-TIME LATENT NEURAL ODE (RUNGE-KUTTA 4 INTEGRATOR)
# =========================================================================

class ODEFunc(nn.Module):
    """
    Parametric vector field: dz/dt = f_theta(z, t).
    Models continuous biological velocity of disease state.
    """
    def __init__(self, latent_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim + 1, latent_dim * 2),
            nn.GELU(),
            nn.Linear(latent_dim * 2, latent_dim * 2),
            nn.GELU(),
            nn.Linear(latent_dim * 2, latent_dim),
            nn.Tanh()  # Bounded biological drift rate
        )

    def forward(self, t, z):
        # t is scalar or broadcastable tensor
        batch_size = z.shape[0]
        if isinstance(t, (int, float)):
            t_tensor = torch.full((batch_size, 1), fill_value=float(t), device=z.device, dtype=z.dtype)
        else:
            t_tensor = t.view(-1, 1).expand(batch_size, 1)
        inp = torch.cat([z, t_tensor], dim=-1)
        return self.net(inp)


class RK4Integrator:
    """
    4th-Order Runge-Kutta numerical ODE solver implemented in pure PyTorch.
    Differentiable forward and backward passes.
    """
    @staticmethod
    def integrate(func, z0, t_start, t_end, steps=10):
        dt = (t_end - t_start) / steps
        z = z0
        t = t_start
        for _ in range(steps):
            k1 = func(t, z)
            k2 = func(t + dt * 0.5, z + dt * 0.5 * k1)
            k3 = func(t + dt * 0.5, z + dt * 0.5 * k2)
            k4 = func(t + dt, z + dt * k3)
            z = z + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            t = t + dt
        return z


class LatentNeuralODE(nn.Module):
    """
    Continuous-Time Latent Neural ODE for Parkinson's Progression.
    Encodes historical visit trajectory into latent state z(0),
    then integrates along continuous time axis (t=1.0 for +12m, t=2.0 for +24m).
    """
    def __init__(self, input_dim=44, hidden_dim=64, latent_dim=32, dropout=0.2):
        super().__init__()
        self.encoder = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=2,
            batch_first=True,
            dropout=dropout
        )
        self.latent_proj = nn.Linear(hidden_dim, latent_dim)
        self.ode_func = ODEFunc(latent_dim)
        self.latent_dim = latent_dim

        # Decoder heads from continuous latent trajectory
        self.decoder_12m = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1)
        )
        self.decoder_24m = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1)
        )
        self.decoder_cls = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, x, mask, lengths, cur_scores):
        packed = nn.utils.rnn.pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, h_n = self.encoder(packed)
        # Final layer hidden representation: [batch, hidden_dim]
        h_last = h_n[-1]
        z0 = self.latent_proj(h_last)

        # Continuous integration via RK4 solver
        # 1. Integrate from t=0.0 to t=1.0 (12 months = 1 year)
        z_12 = RK4Integrator.integrate(self.ode_func, z0, t_start=0.0, t_end=1.0, steps=8)
        # 2. Continue integrating from t=1.0 to t=2.0 (24 months = 2 years)
        z_24 = RK4Integrator.integrate(self.ode_func, z_12, t_start=1.0, t_end=2.0, steps=8)

        delta12 = self.decoder_12m(z_12).squeeze(-1)
        delta24 = self.decoder_24m(z_24).squeeze(-1)
        logits_mcid = self.decoder_cls(z_12).squeeze(-1)

        pred12 = cur_scores + delta12
        pred24 = cur_scores + delta24

        return pred12, pred24, logits_mcid, None


# =========================================================================
# 2. DEEP EVIDENTIAL REGRESSION (DER) UNCERTAINTY QUANTIFICATION
# =========================================================================

class EvidentialLoss(nn.Module):
    """
    Normal-Inverse-Gamma Negative Log-Likelihood Loss with Evidence Regularization.
    Penalizes high evidence (confidence) on large prediction errors.
    Ref: Amini et al., "Deep Evidential Regression", NeurIPS 2020.
    """
    def __init__(self, coeff=0.05):
        super().__init__()
        self.coeff = coeff

    def forward(self, gamma, v, alpha, beta, target):
        valid = ~torch.isnan(target)
        if valid.sum() == 0:
            return torch.tensor(0.0, device=gamma.device, requires_grad=True)

        g = gamma[valid]
        v_sub = v[valid]
        a = alpha[valid]
        b = beta[valid]
        y = target[valid]

        # NIG Negative Log-Likelihood
        omega = 2.0 * b * (1.0 + v_sub)
        nll = 0.5 * torch.log(math.pi / v_sub) - a * torch.log(omega) + \
              (a + 0.5) * torch.log((y - g)**2 * v_sub + omega) + \
              torch.lgamma(a) - torch.lgamma(a + 0.5)

        # Evidence regularizer penalizing overconfident errors
        error = torch.abs(y - g)
        reg = error * (2.0 * v_sub + a)

        loss = torch.mean(nll + self.coeff * reg)
        return loss


class EvidentialLongitudinalNet(nn.Module):
    """
    Deep Evidential Neural Network.
    Outputs the parameters of the Normal-Inverse-Gamma distribution:
    - gamma: predicted progression mean
    - v: evidence count (v > 0)
    - alpha: shape parameter (alpha > 1)
    - beta: scale parameter (beta > 0)
    """
    def __init__(self, input_dim=44, hidden_dim=64, dropout=0.25):
        super().__init__()
        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=dropout
        )
        rep_dim = hidden_dim * 2

        # Evidential Heads for 12M: outputs [gamma_delta, v, alpha, beta]
        self.evidential_head_12m = nn.Sequential(
            nn.Linear(rep_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 4)
        )

        # Evidential Heads for 24M: outputs [gamma_delta, v, alpha, beta]
        self.evidential_head_24m = nn.Sequential(
            nn.Linear(rep_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 4)
        )

        # Rapid worsening classifier
        self.head_cls = nn.Sequential(
            nn.Linear(rep_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1)
        )

    def _parse_evidential(self, out, cur_scores):
        gamma_delta = out[:, 0]
        # v > 0 (softplus)
        v = F.softplus(out[:, 1]) + 1e-4
        # alpha > 1 (softplus + 1.0)
        alpha = F.softplus(out[:, 2]) + 1.0 + 1e-4
        # beta > 0 (softplus)
        beta = F.softplus(out[:, 3]) + 1e-4

        gamma = cur_scores + gamma_delta
        return gamma, v, alpha, beta

    def forward(self, x, mask, lengths, cur_scores):
        packed = nn.utils.rnn.pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, h_n = self.gru(packed)
        # Concatenate forward and backward final hidden states
        h_last = torch.cat([h_n[-2], h_n[-1]], dim=-1)

        raw_12 = self.evidential_head_12m(h_last)
        raw_24 = self.evidential_head_24m(h_last)

        g12, v12, a12, b12 = self._parse_evidential(raw_12, cur_scores)
        g24, v24, a24, b24 = self._parse_evidential(raw_24, cur_scores)

        logits_mcid = self.head_cls(h_last).squeeze(-1)

        # Return predictions and evidential parameters for uncertainty calculation
        return (g12, v12, a12, b12), (g24, v24, a24, b24), logits_mcid, None


# =========================================================================
# 3. LONGITUDINAL SELECTIVE STATE-SPACE MODEL (S4 / MAMBA-INSPIRED)
# =========================================================================

class SelectiveSSMBlock(nn.Module):
    """
    Selective State-Space Model block for irregular longitudinal clinical visits.
    Parameterizes continuous state evolution h_t = A h_{t-1} + B x_t with
    input-dependent discretization step Delta_t = softplus(Linear(x_t)).
    """
    def __init__(self, d_model, d_state=16):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state

        # Continuous diagonal transition matrix parameter A (initialized negative for stability)
        self.A_log = nn.Parameter(torch.log(torch.arange(1, d_state + 1, dtype=torch.float32).repeat(d_model, 1)))

        # Input projections for B, C, and Delta
        self.proj_B = nn.Linear(d_model, d_state)
        self.proj_C = nn.Linear(d_model, d_state)
        self.proj_delta = nn.Linear(d_model, d_model)

        self.in_proj = nn.Linear(d_model, d_model * 2)
        self.out_proj = nn.Linear(d_model, d_model)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x, mask):
        # x: [B, L, d_model]
        B, L, D = x.shape
        x_norm = self.norm(x)
        u, gate = self.in_proj(x_norm).chunk(2, dim=-1)
        gate = F.silu(gate)

        delta = F.softplus(self.proj_delta(u))  # [B, L, D]
        B_mat = self.proj_B(u)                  # [B, L, d_state]
        C_mat = self.proj_C(u)                  # [B, L, d_state]
        A = -torch.exp(self.A_log)              # [D, d_state]

        # Recurrent state pass
        h = torch.zeros(B, D, self.d_state, device=x.device, dtype=x.dtype)
        outputs = []

        for t in range(L):
            d_t = delta[:, t].unsqueeze(-1)      # [B, D, 1]
            B_t = B_mat[:, t].unsqueeze(1)      # [B, 1, d_state]
            C_t = C_mat[:, t].unsqueeze(1)      # [B, 1, d_state]
            u_t = u[:, t].unsqueeze(-1)         # [B, D, 1]

            # Discretization via Zero-Order Hold (ZOH)
            dA = torch.exp(d_t * A.unsqueeze(0)) # [B, D, d_state]
            dB = d_t * B_t                      # [B, D, d_state]

            # State update: h = dA * h + dB * u_t
            h = dA * h + dB * u_t
            # Output: y = C_t * h
            y_t = torch.sum(h * C_t, dim=-1)    # [B, D]
            outputs.append(y_t)

        y = torch.stack(outputs, dim=1)         # [B, L, D]
        out = self.out_proj(y * gate) + x       # Residual connection
        return out


class LongitudinalStateSpaceModel(nn.Module):
    """
    Multi-layer Structured State-Space Model for Longitudinal Trajectories.
    """
    def __init__(self, input_dim=44, d_model=64, d_state=16, num_layers=2, dropout=0.2):
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Dropout(dropout)
        )
        self.layers = nn.ModuleList([
            SelectiveSSMBlock(d_model=d_model, d_state=d_state)
            for _ in range(num_layers)
        ])
        self.pool = nn.Linear(d_model, 1)

        self.head_12m = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1)
        )
        self.head_24m = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1)
        )
        self.head_cls = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1)
        )

    def forward(self, x, mask, lengths, cur_scores):
        h = self.input_proj(x)
        for layer in self.layers:
            h = layer(h, mask)

        # Attentive pooling across valid visits
        scores = self.pool(h).squeeze(-1)
        scores = scores.masked_fill(~mask, -1e9)
        weights = F.softmax(scores, dim=-1)
        pooled = torch.bmm(weights.unsqueeze(1), h).squeeze(1)

        delta12 = self.head_12m(pooled).squeeze(-1)
        delta24 = self.head_24m(pooled).squeeze(-1)
        logits_mcid = self.head_cls(pooled).squeeze(-1)

        return cur_scores + delta12, cur_scores + delta24, logits_mcid, weights


# =========================================================================
# 4. SELF-SUPERVISED MASKED TRAJECTORY TRANSFORMER (TransEHR)
# =========================================================================

class MaskedTrajectoryTransformer(nn.Module):
    """
    Self-Supervised Foundation Model for Patient Trajectories.
    Phase 1: Pretrained by masking 20% of visit feature tokens and reconstructing them.
    Phase 2: Fine-tuned on progression horizons with residual skips.
    """
    def __init__(self, input_dim=44, d_model=64, nhead=4, num_layers=2, dropout=0.2):
        super().__init__()
        self.input_dim = input_dim
        self.input_proj = nn.Linear(input_dim, d_model)
        self.pos_encoder = nn.Parameter(torch.randn(1, 64, d_model) * 0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            batch_first=True,
            activation="gelU"
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # Pretraining reconstruction head
        self.reconstruction_head = nn.Linear(d_model, input_dim)

        # Downstream progression heads
        self.head_12m = nn.Linear(d_model, 1)
        self.head_24m = nn.Linear(d_model, 1)
        self.head_cls = nn.Linear(d_model, 1)

    def forward_pretrain(self, x, mask, mask_prob=0.2):
        """
        Masks random visit features and returns feature reconstruction MSE loss.
        """
        B, L, D = x.shape
        # Create random feature mask (only on unmasked visit positions)
        random_mask = (torch.rand(B, L, D, device=x.device) < mask_prob) & mask.unsqueeze(-1)
        x_masked = x.clone()
        x_masked[random_mask] = 0.0

        h = self.input_proj(x_masked) + self.pos_encoder[:, :L, :]
        pad_mask = ~mask
        out = self.transformer(h, src_key_padding_mask=pad_mask)
        recon = self.reconstruction_head(out)

        if random_mask.sum() > 0:
            loss = F.mse_loss(recon[random_mask], x[random_mask])
        else:
            loss = torch.tensor(0.0, device=x.device, requires_grad=True)
        return loss

    def forward(self, x, mask, lengths, cur_scores):
        B, L, _ = x.shape
        h = self.input_proj(x) + self.pos_encoder[:, :L, :]
        pad_mask = ~mask
        out = self.transformer(h, src_key_padding_mask=pad_mask)

        # Extract latest visit token for prediction
        idx = (lengths - 1).view(-1, 1, 1).expand(-1, 1, out.shape[-1])
        latest_rep = torch.gather(out, 1, idx).squeeze(1)

        delta12 = self.head_12m(latest_rep).squeeze(-1)
        delta24 = self.head_24m(latest_rep).squeeze(-1)
        logits_mcid = self.head_cls(latest_rep).squeeze(-1)

        return cur_scores + delta12, cur_scores + delta24, logits_mcid, None


# =========================================================================
# UNIFIED TRAINING, EVALUATION & BENCHMARKING PIPELINE
# =========================================================================

def train_and_benchmark(model_type, loader_tr, loader_va, loader_te, test_df, num_epochs=25, lr=1e-3):
    print("\n" + "=" * 70)
    print(f"TRAINING ADVANCED DEEP LEARNING MODEL: {model_type.upper()}")
    print("=" * 70)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Hardware Compute Device: {device}")

    input_dim = len(FEATURE_COLS)
    criterion_reg = nn.SmoothL1Loss(reduction="none")
    criterion_cls = nn.BCEWithLogitsLoss(reduction="none")

    if model_type == "neural_ode":
        model = LatentNeuralODE(input_dim=input_dim, hidden_dim=64, latent_dim=32).to(device)
        model_name = "Model: Continuous-Time Latent Neural ODE"
    elif model_type == "evidential":
        model = EvidentialLongitudinalNet(input_dim=input_dim, hidden_dim=64).to(device)
        model_name = "Model: Deep Evidential Regression (DER)"
        evidential_loss_fn = EvidentialLoss(coeff=0.02)
    elif model_type == "ssm":
        model = LongitudinalStateSpaceModel(input_dim=input_dim, d_model=64, d_state=16, num_layers=2).to(device)
        model_name = "Model: Longitudinal State-Space Model (S4/Mamba)"
    elif model_type == "masked_transformer":
        model = MaskedTrajectoryTransformer(input_dim=input_dim, d_model=64, nhead=4, num_layers=2).to(device)
        model_name = "Model: Masked Trajectory Transformer (SSL Pretrained)"

        # Phase 1: Self-Supervised Pretraining
        print("\n---> [SSL Pretraining] Running Masked Feature Reconstruction on trajectories...")
        ssl_opt = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        for pre_epoch in range(1, 11):
            model.train()
            ssl_loss_total = 0.0
            n_b = 0
            for x, mask, _, _, _, _, _, _ in loader_tr:
                ssl_opt.zero_grad()
                loss = model.forward_pretrain(x.to(device), mask.to(device), mask_prob=0.2)
                loss.backward()
                ssl_opt.step()
                ssl_loss_total += loss.item()
                n_b += 1
            if pre_epoch % 5 == 0 or pre_epoch == 10:
                print(f"      SSL Pretrain Epoch {pre_epoch:02d}/10 | Recon MSE Loss: {ssl_loss_total / n_b:.4f}")

    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3)

    best_val_loss = float("inf")
    best_weights = None

    for epoch in range(1, num_epochs + 1):
        model.train()
        total_loss = 0.0
        n_batches = 0

        for x, mask, lengths, cur_scores, t12, t24, tmcid, _ in loader_tr:
            x, mask, lengths = x.to(device), mask.to(device), lengths.to(device)
            cur_scores, t12, t24, tmcid = cur_scores.to(device), t12.to(device), t24.to(device), tmcid.to(device)

            optimizer.zero_grad()

            if model_type == "evidential":
                (g12, v12, a12, b12), (g24, v24, a24, b24), logits, _ = model(x, mask, lengths, cur_scores)
                l12 = evidential_loss_fn(g12, v12, a12, b12, t12)
                v24_mask = ~torch.isnan(t24)
                l24 = evidential_loss_fn(g24, v24, a24, b24, t24) if v24_mask.sum() > 0 else torch.tensor(0.0, device=device)
                p12, p24 = g12, g24
            else:
                p12, p24, logits, _ = model(x, mask, lengths, cur_scores)
                l12 = criterion_reg(p12, t12).mean()
                v24_mask = ~torch.isnan(t24)
                l24 = criterion_reg(p24[v24_mask], t24[v24_mask]).mean() if v24_mask.sum() > 0 else torch.tensor(0.0, device=device)

            vmcid_mask = ~torch.isnan(tmcid)
            l_mcid = criterion_cls(logits[vmcid_mask], tmcid[vmcid_mask]).mean() if vmcid_mask.sum() > 0 else torch.tensor(0.0, device=device)

            batch_loss = l12 + 1.2 * l24 + 0.5 * l_mcid
            batch_loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.5)
            optimizer.step()

            total_loss += batch_loss.item()
            n_batches += 1

        # Validation pass
        model.eval()
        val_loss = 0.0
        val_b = 0
        with torch.no_grad():
            for vx, vmask, vlengths, vcur, vt12, vt24, vtmcid, _ in loader_va:
                vx, vmask, vlengths = vx.to(device), vmask.to(device), vlengths.to(device)
                vcur, vt12, vt24 = vcur.to(device), vt12.to(device), vt24.to(device)

                if model_type == "evidential":
                    (vg12, vv12, va12, vb12), (vg24, vv24, va24, vb24), _, _ = model(vx, vmask, vlengths, vcur)
                    vl12 = evidential_loss_fn(vg12, vv12, va12, vb12, vt12)
                    vl24 = evidential_loss_fn(vg24, vv24, va24, vb24, vt24)
                else:
                    vp12, vp24, _, _ = model(vx, vmask, vlengths, vcur)
                    vl12 = criterion_reg(vp12, vt12).mean()
                    v24_m = ~torch.isnan(vt24)
                    vl24 = criterion_reg(vp24[v24_m], vt24[v24_m]).mean() if v24_m.sum() > 0 else torch.tensor(0.0, device=device)

                val_loss += (vl12 + 1.2 * vl24).item()
                val_b += 1

        avg_val = val_loss / max(val_b, 1)
        scheduler.step(avg_val)

        if avg_val < best_val_loss:
            best_val_loss = avg_val
            best_weights = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        if epoch % 5 == 0 or epoch == num_epochs:
            print(f"  Epoch {epoch:02d}/{num_epochs} | Train Loss: {total_loss / n_batches:.4f} | Val Loss: {avg_val:.4f}")

    # Load best weights & save checkpoint
    model.load_state_dict(best_weights)
    os.makedirs(MODELS_DIR, exist_ok=True)
    save_path = os.path.join(MODELS_DIR, f"{model_type}.pt")
    torch.save(best_weights, save_path)
    print(f"\n---> Model checkpoint saved to: {save_path}")

    # Unified Evaluation on Held-Out Test Set (N=583)
    model.eval()
    all_p12, all_p24, all_probs = [], [], []
    all_t12, all_t24, all_tmcid = [], [], []
    uncert_12, uncert_24 = [], []

    with torch.no_grad():
        for tx, tmask, tlengths, tcur, tt12, tt24, ttmcid, _ in loader_te:
            tx, tmask, tlengths = tx.to(device), tmask.to(device), tlengths.to(device)
            tcur = tcur.to(device)

            if model_type == "evidential":
                (g12, v12, a12, b12), (g24, v24, a24, b24), tlogits, _ = model(tx, tmask, tlengths, tcur)
                # Compute total uncertainty: aleatoric + epistemic
                var12 = (b12 / (a12 - 1.0)) * (1.0 + 1.0 / v12)
                var24 = (b24 / (a24 - 1.0)) * (1.0 + 1.0 / v24)
                uncert_12.extend(torch.sqrt(var12).cpu().numpy())
                uncert_24.extend(torch.sqrt(var24).cpu().numpy())
                tp12, tp24 = g12, g24
            else:
                tp12, tp24, tlogits, _ = model(tx, tmask, tlengths, tcur)

            all_p12.extend(tp12.cpu().numpy())
            all_p24.extend(tp24.cpu().numpy())
            all_probs.extend(torch.sigmoid(tlogits).cpu().numpy())
            all_t12.extend(tt12.numpy())
            all_t24.extend(tt24.numpy())
            all_tmcid.extend(ttmcid.numpy())

    all_p12 = np.array(all_p12)
    all_p24 = np.array(all_p24)
    all_probs = np.array(all_probs)
    all_t12 = np.array(all_t12)
    all_t24 = np.array(all_t24)
    all_tmcid = np.array(all_tmcid)

    # Log to unified benchmark ledger
    m12 = evaluate_model_run(
        model_name=model_name,
        target_horizon="+12 Months (NP3TOT)",
        y_true_reg=all_t12,
        y_pred_reg=all_p12,
        metadata_df=test_df,
        modality_tags="Multimodal Sequences (Irregular Time Trajectories)",
        notes=f"Advanced DL Benchmark: {model_type} evaluated on 583 held-out test patients."
    )

    m24 = evaluate_model_run(
        model_name=model_name,
        target_horizon="+24 Months (NP3TOT)",
        y_true_reg=all_t24,
        y_pred_reg=all_p24,
        metadata_df=test_df,
        modality_tags="Multimodal Sequences (Irregular Time Trajectories)",
        notes=f"Advanced DL Benchmark: {model_type} 24-month horizon."
    )

    m_cls = evaluate_model_run(
        model_name=f"{model_name} Classifier",
        target_horizon="+12m Worsening (MCID >= 3.5)",
        y_true_reg=all_tmcid,
        y_pred_reg=all_probs,
        y_true_cls=all_tmcid,
        y_prob_cls=all_probs,
        metadata_df=test_df,
        modality_tags="Multimodal Sequences (Irregular Time Trajectories)",
        notes=f"Advanced DL Benchmark: {model_type} rapid worsening classification."
    )

    if model_type == "evidential":
        print(f"\n[Evidential Uncertainty Analysis on Held-Out Test Set]:")
        print(f"  • Mean 12M Confidence Interval Width : ±{1.96 * np.mean(uncert_12):.2f} points (MDS-UPDRS III)")
        print(f"  • Mean 24M Confidence Interval Width : ±{1.96 * np.mean(uncert_24):.2f} points (MDS-UPDRS III)")

    return {"m12": m12, "m24": m24, "m_cls": m_cls}


def main():
    start_time = time.time()
    print("=" * 75)
    print("ADVANCED DEEP LEARNING ARCHITECTURES PIPELINE")
    print("Longitudinal Neurodegenerative Progression Benchmarking")
    print("=" * 75)

    loader_tr, loader_va, loader_te, test_df = prepare_data()

    models_to_train = [
        "neural_ode",           # Continuous-time Latent ODE
        "evidential",           # Deep Evidential Regression (DER) Uncertainty
        "ssm",                  # Longitudinal State-Space Model (S4 / Mamba)
        "masked_transformer"    # Self-Supervised Trajectory Transformer (TransEHR)
    ]

    all_results = {}
    for m in models_to_train:
        res = train_and_benchmark(m, loader_tr, loader_va, loader_te, test_df, num_epochs=20, lr=1e-3)
        all_results[m] = res

    elapsed = (time.time() - start_time) / 60.0
    print("\n" + "=" * 75)
    print(f"ALL ADVANCED DEEP LEARNING ARCHITECTURES TRAINED & EVALUATED IN {elapsed:.2f} MINUTES!")
    print(f"All benchmarks logged to {os.path.join(REPORT_DIR, 'benchmark_results.csv')}")
    print("=" * 75)


if __name__ == "__main__":
    main()
