"""Standalone physiological Transformer inference."""

from pathlib import Path

from types import SimpleNamespace

import warnings

import numpy as np

import torch

from torch import nn

from scipy.special import ndtr

WIDTH = 48

HEADS = 4

DROPOUT = 0.15

MAX_BEATS = 33

GEOMETRY_T = np.array([-250.0, -247.22222222222223, -244.44444444444446, -241.66666666666666, -238.88888888888889, -236.11111111111111, -233.33333333333334, -230.55555555555554, -227.77777777777777, -225.0, -222.22222222222223, -219.44444444444446, -216.66666666666666, -213.88888888888889, -211.11111111111111, -208.33333333333334, -205.55555555555554, -202.77777777777777, -200.0, -197.22222222222223, -194.44444444444446, -191.66666666666666, -188.88888888888889, -186.11111111111111, -183.33333333333334, -180.55555555555554, -177.77777777777777, -175.0, -172.22222222222223, -169.44444444444446, -166.66666666666666, -163.88888888888889, -161.11111111111111, -158.33333333333334, -155.55555555555554, -152.77777777777777, -150.0, -147.22222222222223, -144.44444444444446, -141.66666666666666, -138.88888888888889, -136.11111111111111, -133.33333333333334, -130.55555555555554, -127.77777777777777, -125.0, -122.22222222222223, -119.44444444444444, -116.66666666666667, -113.88888888888889, -111.11111111111111, -108.33333333333333, -105.55555555555556, -102.77777777777777, -100.0, -97.22222222222223, -94.44444444444444, -91.66666666666667, -88.88888888888889, -86.11111111111111, -83.33333333333333, -80.55555555555556, -77.77777777777777, -75.0, -72.22222222222223, -69.44444444444444, -66.66666666666667, -63.888888888888886, -61.111111111111114, -58.333333333333336, -55.55555555555556, -52.77777777777778, -50.0, -47.22222222222222, -44.44444444444444, -41.666666666666664, -38.888888888888886, -36.111111111111114, -33.333333333333336, -30.555555555555557, -27.77777777777778, -25.0, -22.22222222222222, -19.444444444444443, -16.666666666666668, -13.88888888888889, -11.11111111111111, -8.333333333333334, -5.555555555555555, -2.7777777777777777, 0.0, 2.7777777777777777, 5.555555555555555, 8.333333333333334, 11.11111111111111, 13.88888888888889, 16.666666666666668, 19.444444444444443, 22.22222222222222, 25.0, 27.77777777777778, 30.555555555555557, 33.333333333333336, 36.111111111111114, 38.888888888888886, 41.666666666666664, 44.44444444444444, 47.22222222222222, 50.0, 52.77777777777778, 55.55555555555556, 58.333333333333336, 61.111111111111114, 63.888888888888886, 66.66666666666667, 69.44444444444444, 72.22222222222223, 75.0, 77.77777777777777, 80.55555555555556, 83.33333333333333, 86.11111111111111, 88.88888888888889, 91.66666666666667, 94.44444444444444, 97.22222222222223, 100.0, 102.77777777777777, 105.55555555555556, 108.33333333333333, 111.11111111111111, 113.88888888888889, 116.66666666666667, 119.44444444444444, 122.22222222222223, 125.0, 127.77777777777777, 130.55555555555554, 133.33333333333334, 136.11111111111111, 138.88888888888889, 141.66666666666666, 144.44444444444446, 147.22222222222223, 150.0, 152.77777777777777, 155.55555555555554, 158.33333333333334, 161.11111111111111, 163.88888888888889, 166.66666666666666, 169.44444444444446, 172.22222222222223, 175.0, 177.77777777777777, 180.55555555555554, 183.33333333333334, 186.11111111111111, 188.88888888888889, 191.66666666666666, 194.44444444444446, 197.22222222222223, 200.0, 202.77777777777777, 205.55555555555554, 208.33333333333334, 211.11111111111111, 213.88888888888889, 216.66666666666666, 219.44444444444446, 222.22222222222223, 225.0, 227.77777777777777, 230.55555555555554, 233.33333333333334, 236.11111111111111, 238.88888888888889, 241.66666666666666, 244.44444444444446, 247.22222222222223, 250.0, 252.77777777777777, 255.55555555555554, 258.3333333333333, 261.1111111111111, 263.8888888888889, 266.6666666666667, 269.44444444444446, 272.22222222222223, 275.0, 277.77777777777777, 280.55555555555554, 283.3333333333333, 286.1111111111111, 288.8888888888889, 291.6666666666667, 294.44444444444446, 297.22222222222223, 300.0, 302.77777777777777, 305.55555555555554, 308.3333333333333, 311.1111111111111, 313.8888888888889, 316.6666666666667, 319.44444444444446, 322.22222222222223, 325.0, 327.77777777777777, 330.55555555555554, 333.3333333333333, 336.1111111111111, 338.8888888888889, 341.6666666666667, 344.44444444444446, 347.22222222222223, 350.0, 352.77777777777777, 355.55555555555554, 358.3333333333333, 361.1111111111111, 363.8888888888889, 366.6666666666667, 369.44444444444446, 372.22222222222223, 375.0, 377.77777777777777, 380.55555555555554, 383.3333333333333, 386.1111111111111, 388.8888888888889, 391.6666666666667, 394.44444444444446, 397.22222222222223, 400.0, 402.77777777777777, 405.55555555555554, 408.3333333333333, 411.1111111111111, 413.8888888888889, 416.6666666666667, 419.44444444444446, 422.22222222222223, 425.0, 427.77777777777777, 430.55555555555554, 433.3333333333333, 436.1111111111111, 438.8888888888889, 441.6666666666667, 444.44444444444446, 447.22222222222223, 450.0, 452.77777777777777, 455.55555555555554, 458.3333333333333, 461.1111111111111, 463.8888888888889, 466.6666666666667, 469.44444444444446, 472.22222222222223, 475.0, 477.77777777777777, 480.55555555555554, 483.3333333333333, 486.1111111111111, 488.8888888888889, 491.6666666666667, 494.44444444444446, 497.22222222222223, 500.0, 502.77777777777777, 505.55555555555554, 508.3333333333333, 511.1111111111111, 513.8888888888889, 516.6666666666666, 519.4444444444445, 522.2222222222222, 525.0, 527.7777777777778, 530.5555555555555, 533.3333333333334, 536.1111111111111, 538.8888888888889, 541.6666666666666, 544.4444444444445, 547.2222222222222], dtype='float64')

LEADS = ['I', 'II', 'III', 'aVR', 'aVL', 'aVF', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6']

COMP = ['P+', 'P-', 'Q+', 'Q-', 'R+', 'R-', 'S+', 'S-', 'T+', 'T-']

FIELDS = ['weight_mV', 'midpoint_ms', 'spread_ms']

SIGNS = np.array([1, -1, -1, 1, 1, -1, -1, 1, 1, -1], dtype='int64')

T = np.array([-250.0, -247.22222222222223, -244.44444444444446, -241.66666666666666, -238.88888888888889, -236.11111111111111, -233.33333333333334, -230.55555555555554, -227.77777777777777, -225.0, -222.22222222222223, -219.44444444444446, -216.66666666666666, -213.88888888888889, -211.11111111111111, -208.33333333333334, -205.55555555555554, -202.77777777777777, -200.0, -197.22222222222223, -194.44444444444446, -191.66666666666666, -188.88888888888889, -186.11111111111111, -183.33333333333334, -180.55555555555554, -177.77777777777777, -175.0, -172.22222222222223, -169.44444444444446, -166.66666666666666, -163.88888888888889, -161.11111111111111, -158.33333333333334, -155.55555555555554, -152.77777777777777, -150.0, -147.22222222222223, -144.44444444444446, -141.66666666666666, -138.88888888888889, -136.11111111111111, -133.33333333333334, -130.55555555555554, -127.77777777777777, -125.0, -122.22222222222223, -119.44444444444444, -116.66666666666667, -113.88888888888889, -111.11111111111111, -108.33333333333333, -105.55555555555556, -102.77777777777777, -100.0, -97.22222222222223, -94.44444444444444, -91.66666666666667, -88.88888888888889, -86.11111111111111, -83.33333333333333, -80.55555555555556, -77.77777777777777, -75.0, -72.22222222222223, -69.44444444444444, -66.66666666666667, -63.888888888888886, -61.111111111111114, -58.333333333333336, -55.55555555555556, -52.77777777777778, -50.0, -47.22222222222222, -44.44444444444444, -41.666666666666664, -38.888888888888886, -36.111111111111114, -33.333333333333336, -30.555555555555557, -27.77777777777778, -25.0, -22.22222222222222, -19.444444444444443, -16.666666666666668, -13.88888888888889, -11.11111111111111, -8.333333333333334, -5.555555555555555, -2.7777777777777777, 0.0, 2.7777777777777777, 5.555555555555555, 8.333333333333334, 11.11111111111111, 13.88888888888889, 16.666666666666668, 19.444444444444443, 22.22222222222222, 25.0, 27.77777777777778, 30.555555555555557, 33.333333333333336, 36.111111111111114, 38.888888888888886, 41.666666666666664, 44.44444444444444, 47.22222222222222, 50.0, 52.77777777777778, 55.55555555555556, 58.333333333333336, 61.111111111111114, 63.888888888888886, 66.66666666666667, 69.44444444444444, 72.22222222222223, 75.0, 77.77777777777777, 80.55555555555556, 83.33333333333333, 86.11111111111111, 88.88888888888889, 91.66666666666667, 94.44444444444444, 97.22222222222223, 100.0, 102.77777777777777, 105.55555555555556, 108.33333333333333, 111.11111111111111, 113.88888888888889, 116.66666666666667, 119.44444444444444, 122.22222222222223, 125.0, 127.77777777777777, 130.55555555555554, 133.33333333333334, 136.11111111111111, 138.88888888888889, 141.66666666666666, 144.44444444444446, 147.22222222222223, 150.0, 152.77777777777777, 155.55555555555554, 158.33333333333334, 161.11111111111111, 163.88888888888889, 166.66666666666666, 169.44444444444446, 172.22222222222223, 175.0, 177.77777777777777, 180.55555555555554, 183.33333333333334, 186.11111111111111, 188.88888888888889, 191.66666666666666, 194.44444444444446, 197.22222222222223, 200.0, 202.77777777777777, 205.55555555555554, 208.33333333333334, 211.11111111111111, 213.88888888888889, 216.66666666666666, 219.44444444444446, 222.22222222222223, 225.0, 227.77777777777777, 230.55555555555554, 233.33333333333334, 236.11111111111111, 238.88888888888889, 241.66666666666666, 244.44444444444446, 247.22222222222223, 250.0, 252.77777777777777, 255.55555555555554, 258.3333333333333, 261.1111111111111, 263.8888888888889, 266.6666666666667, 269.44444444444446, 272.22222222222223, 275.0, 277.77777777777777, 280.55555555555554, 283.3333333333333, 286.1111111111111, 288.8888888888889, 291.6666666666667, 294.44444444444446, 297.22222222222223, 300.0, 302.77777777777777, 305.55555555555554, 308.3333333333333, 311.1111111111111, 313.8888888888889, 316.6666666666667, 319.44444444444446, 322.22222222222223, 325.0, 327.77777777777777, 330.55555555555554, 333.3333333333333, 336.1111111111111, 338.8888888888889, 341.6666666666667, 344.44444444444446, 347.22222222222223, 350.0, 352.77777777777777, 355.55555555555554, 358.3333333333333, 361.1111111111111, 363.8888888888889, 366.6666666666667, 369.44444444444446, 372.22222222222223, 375.0, 377.77777777777777, 380.55555555555554, 383.3333333333333, 386.1111111111111, 388.8888888888889, 391.6666666666667, 394.44444444444446, 397.22222222222223, 400.0, 402.77777777777777, 405.55555555555554, 408.3333333333333, 411.1111111111111, 413.8888888888889, 416.6666666666667, 419.44444444444446, 422.22222222222223, 425.0, 427.77777777777777, 430.55555555555554, 433.3333333333333, 436.1111111111111, 438.8888888888889, 441.6666666666667, 444.44444444444446, 447.22222222222223, 450.0, 452.77777777777777, 455.55555555555554, 458.3333333333333, 461.1111111111111, 463.8888888888889, 466.6666666666667, 469.44444444444446, 472.22222222222223, 475.0, 477.77777777777777, 480.55555555555554, 483.3333333333333, 486.1111111111111, 488.8888888888889, 491.6666666666667, 494.44444444444446, 497.22222222222223, 500.0, 502.77777777777777, 505.55555555555554, 508.3333333333333, 511.1111111111111, 513.8888888888889, 516.6666666666666, 519.4444444444445, 522.2222222222222, 525.0, 527.7777777777778, 530.5555555555555, 533.3333333333334, 536.1111111111111, 538.8888888888889, 541.6666666666666, 544.4444444444445, 547.2222222222222], dtype='float64')

W = np.array([-219.44444444444446, -216.66666666666666, -213.88888888888889, -211.11111111111111, -208.33333333333334, -205.55555555555554, -202.77777777777777, -200.0, -197.22222222222223, -194.44444444444446, -191.66666666666666, -188.88888888888889, -186.11111111111111, -183.33333333333334, -180.55555555555554, -177.77777777777777, -175.0, -172.22222222222223, -169.44444444444446, -166.66666666666666, -163.88888888888889, -161.11111111111111, -158.33333333333334, -155.55555555555554, -152.77777777777777, -150.0, -147.22222222222223, -144.44444444444446, -141.66666666666666, -138.88888888888889, -136.11111111111111, -133.33333333333334, -130.55555555555554, -127.77777777777777, -125.0, -122.22222222222223, -119.44444444444444, -116.66666666666667, -113.88888888888889, -111.11111111111111, -108.33333333333333, -105.55555555555556, -102.77777777777777, -100.0, -97.22222222222223, -94.44444444444444, -91.66666666666667, -88.88888888888889, -86.11111111111111, -83.33333333333333, -80.55555555555556, -77.77777777777777, -75.0, -72.22222222222223, -69.44444444444444, -66.66666666666667, -63.888888888888886, -61.111111111111114], dtype='float64')

FEATURES = ['P_pair_span_mV', 'P_derivative_centroid_ms', 'P_derivative_width_ms', 'P_late_minus_early_mV', 'preQRS_decoded_span_mV', 'P_span_MAD_mV', 'P_shape_coherence', 'short_RR_P_span_delta_mV']

NAMES = ('previous_rr_s', 'following_rr_s', 'delta_rr_s', 'median_rr_s', 'log_previous_relative_rr', 'anchor_position_s')

def require(condition, message):
    if not condition:
        raise ValueError(message)


check = require

def geometry_decode(x):
    # Decode the voltage contributions of all ten CDF components.
    cdf = ndtr(
        (GEOMETRY_T - x[..., 1, None])
        / x[..., 2, None]
    )

    cdf[..., 8:, :] = 1 - cdf[..., 8:, :]

    signs = np.array([
        1, -1, -1, 1, 1,
        -1, -1, 1, 1, -1,
    ])

    return np.sum(
        cdf * (x[..., 0] * signs)[..., None],
        axis=-2,
    )


geo = SimpleNamespace(decode=geometry_decode)

def layer():
    return nn.TransformerEncoderLayer(
        d_model=WIDTH,
        nhead=HEADS,
        dim_feedforward=WIDTH * 3,
        dropout=DROPOUT,
        activation="gelu",
        batch_first=True,
        norm_first=True,
    )


class HierarchicalTransformer(nn.Module):
    def __init__(self, variant):
        super().__init__()

        self.variant = variant

        self.temporal = variant in (
            "C_temporal",
            "E_hierarchical",
            "F_morphology",
            "G_diagnostic",
            "H_physiological",
        )

        self.spatial = variant in (
            "D_spatial",
            "E_hierarchical",
            "F_morphology",
            "G_diagnostic",
            "H_physiological",
        )

        self.morphology = variant in (
            "F_morphology",
            "G_diagnostic",
            "H_physiological",
        )

        self.diagnostic = variant in (
            "G_diagnostic",
            "H_physiological",
        )

        self.physiology = variant == "H_physiological"

        self.lead_embedding = nn.Parameter(
            torch.randn(1, 12, WIDTH) * 0.02
        )

        if self.morphology:
            # P, Q, R and S each have six parameters.
            # The invariant T-wave embedding has nine.
            self.wave_encoders = nn.ModuleList([
                nn.Linear(size, WIDTH)
                for size in (6, 6, 6, 6, 9)
            ])

            self.wave_embedding = nn.Parameter(
                torch.randn(1, 5, WIDTH) * 0.02
            )

            self.wave_attention = layer()

            self.wave_pool = nn.Linear(WIDTH, 1)

            self.baseline_encoder = nn.Linear(1, WIDTH)

        else:
            self.beat_encoder = nn.Sequential(
                nn.Linear(34, WIDTH),
                nn.GELU(),
                nn.LayerNorm(WIDTH),
            )

        if self.physiology:
            self.physiology_encoder = nn.Sequential(
                nn.Linear(6, WIDTH),
                nn.GELU(),
                nn.Linear(WIDTH, WIDTH),
            )

        if self.temporal:
            self.position = nn.Parameter(
                torch.randn(1, MAX_BEATS, WIDTH) * 0.02
            )

            self.temporal_attention = layer()
            self.beat_pool = nn.Linear(WIDTH, 1)

        if self.spatial:
            self.lead_attention = layer()

        self.norm = nn.LayerNorm(WIDTH)

        if self.diagnostic:
            # Each diagnostic class learns a separate lead query.
            self.queries = nn.Parameter(
                torch.randn(1, 5, WIDTH) * 0.02
            )

            self.query_attention = nn.MultiheadAttention(
                WIDTH,
                HEADS,
                dropout=DROPOUT,
                batch_first=True,
            )

            self.query_norm = nn.LayerNorm(WIDTH)

            self.classifiers = nn.ModuleList([
                nn.Linear(WIDTH, 1)
                for _ in range(5)
            ])

        else:
            self.lead_pool = nn.Linear(WIDTH, 1)

            self.classifier = nn.Sequential(
                nn.Linear(WIDTH, WIDTH),
                nn.GELU(),
                nn.Dropout(DROPOUT),
                nn.Linear(WIDTH, 5),
            )

    def forward(self, x, valid):
        # [batch_size x n_beats x n_leads x n_features]
        batch, beats, leads, fields = x.shape

        if self.morphology:
            # Separate the five morphological waveform groups
            groups = torch.split(
                x[..., :33],
                [6, 6, 6, 6, 9],
                dim=-1,
            )

            # Encode waveform groups independently
            h = torch.stack(
                [
                    encoder(group)
                    for encoder, group in zip(
                        self.wave_encoders, groups
                    )
                ],
                dim=-2,
            )

            # [batch_size * n_beats * n_leads x n_groups x d_model]
            h = h.reshape(-1, 5, WIDTH)

            # Contextualize waveform groups within each lead-beat
            h = self.wave_attention(
                h + self.wave_embedding
            )

            # Pool the five wave tokens within each beat and lead
            weights = torch.softmax(
                self.wave_pool(h), dim=1
            )

            h = (h * weights).sum(dim=1)

            h = h.reshape(
                batch, beats, leads, WIDTH
            )

            # Incorporate fitted baseline voltage
            h = h + self.baseline_encoder(
                x[..., 33:34]
            )

        else:
            h = self.beat_encoder(x[..., :34])

        # Incorporate reconstructed physiological features
        if self.physiology:
            h = h + self.physiology_encoder(
                x[..., 34:40]
            )

        # Process heartbeat sequences independently for each lead.
        h = h.permute(
            0, 2, 1, 3
        ).reshape(batch * leads, beats, WIDTH)

        # Broadcast heartbeat validity across leads
        mask = valid[:, None, :].expand(
            batch, leads, beats
        ).reshape(batch * leads, beats)

        if self.temporal:
            # Temporal position embeddings
            h = h + self.position[:, :beats]

            # Temporal attention over valid heartbeats
            h = self.temporal_attention(
                h, src_key_padding_mask=~mask
            )

            scores = self.beat_pool(h).squeeze(-1)
            # Exclude padded beats from temporal pooling
            scores = scores.masked_fill(~mask, -1e9)

            weights = torch.softmax(scores, dim=1)

            h = (
                h * weights.unsqueeze(-1)
            ).sum(dim=1)

        else:
            h = (
                h * mask.unsqueeze(-1)
            ).sum(dim=1) / mask.sum(
                dim=1, keepdim=True
            ).clamp_min(1)

        # [batch_size x n_leads x d_model]
        h = h.reshape(batch, leads, WIDTH)
        h = h + self.lead_embedding

        # Spatial attention across ECG leads
        if self.spatial:
            h = self.lead_attention(h)

        h = self.norm(h)

        if self.diagnostic:
            # Class-specific diagnostic query embeddings
            queries = self.queries.expand(
                batch, -1, -1
            )

            # Diagnostic cross-attention over lead representations
            attended, weights = self.query_attention(
                queries,
                h,
                h,
                need_weights=True,
            )

            attended = self.query_norm(
                attended + queries
            )

            # Independent diagnostic readout heads
            logits = torch.cat(
                [
                    head(attended[:, i])
                    for i, head in enumerate(
                        self.classifiers
                    )
                ],
                dim=1,
            )

        else:
            # Share one lead weighting across all five diagnoses
            weights = torch.softmax(
                self.lead_pool(h).squeeze(-1),
                dim=1,
            )

            # Shared lead representation for the non-query control
            pooled = (
                h * weights.unsqueeze(-1)
            ).sum(dim=1)

            logits = self.classifier(pooled)

            # Broadcast shared lead weights across diagnostic classes
            weights = weights[:, None, :].expand(
                -1, 5, -1
            )

        return logits, weights


def encode_beats(x, baseline):
    # Retain separate beats and construct an invariant T-wave pair.
    a = x[..., 8, :]
    b = x[..., 9, :] * [-1.0, 1.0, 1.0]

    d = a - b
    u, v = np.triu_indices(3)

    # Exchange-invariant T-wave pair representation
    pair = np.concatenate(
        [a + b, d[..., u] * d[..., v]],
        axis=-1,
    )

    # Combine waveform morphology and baseline voltage
    core = np.concatenate(
        [
            x[..., :8, :].reshape(*baseline.shape, 24),
            pair,
            baseline[..., None],
        ],
        axis=-1,
    )

    # Derive complementary morphology from reconstructed voltage.
    waveform = geo.decode(x)

    # Fixed QRS and late-wave reconstruction windows
    qrs = waveform[..., 68:120]
    late = waveform[..., 130:260]

    # Voltage extrema, peak-to-peak amplitude and RMS features
    physiology = np.stack(
        [
            qrs.max(axis=-1),
            qrs.min(axis=-1),
            np.ptp(qrs, axis=-1),
            late.max(axis=-1),
            late.min(axis=-1),
            np.sqrt(np.mean(late ** 2, axis=-1)),
        ],
        axis=-1,
    )

    # Append QRS and late-window measurements to each lead's beat features
    features = np.concatenate(
        [core, physiology], axis=-1
    )

    return np.ascontiguousarray(
        features.transpose(1, 0, 2),
        dtype=np.float32,
    )


ac = SimpleNamespace(HierarchicalTransformer=HierarchicalTransformer, encode_beats=encode_beats)

def base_architecture():
    import torch
    from torch import nn

    class Unified(nn.Module):
        def __init__(self):
            super().__init__()

            self.lead = nn.Parameter(torch.randn(1, 12, 48) * .02)
            self.position = nn.Parameter(torch.randn(1, 33, 48) * .02)
            self.query = nn.Parameter(torch.randn(1, 71, 48) * .02)

            self.morph_norm = nn.LayerNorm(48)
            self.time_projection = nn.Linear(12, 48)

            self.temporal = nn.TransformerEncoderLayer(
                d_model=48,
                nhead=4,
                dim_feedforward=96,
                dropout=.1,
                activation="gelu",
                batch_first=True,
            )

            self.attention = nn.MultiheadAttention(
                48, 4, dropout=.1, batch_first=True
            )
            self.norm = nn.LayerNorm(48)

            self.weight = nn.Parameter(torch.empty(71, 48))
            nn.init.uniform_(self.weight, -48**-.5, 48**-.5)
            self.bias = nn.Parameter(torch.zeros(71))

        def forward(self, m, t, pad, arm):
            memories = []
            masks = []

            if arm != "timing":
                memories.append(self.morph_norm(m) + self.lead)
                masks.append(
                    torch.zeros(
                        m.shape[:2], dtype=torch.bool, device=m.device
                    )
                )

            if arm != "morphology":
                t = t.masked_fill(pad.unsqueeze(-1), 0)
                z = self.time_projection(t)
                z = z + self.position[:, :t.shape[1]]
                z = self.temporal(z, src_key_padding_mask=pad)
                memories.append(z)
                masks.append(pad)

            memory = torch.cat(memories, dim=1)
            mask = torch.cat(masks, dim=1)

            q = self.query.expand(len(m), -1, -1)
            z, _ = self.attention(
                q, memory, memory,
                key_padding_mask=mask,
                need_weights=False,
            )
            z = self.norm(q + z)

            return (z * self.weight).sum(-1) + self.bias

    return Unified


a = SimpleNamespace(architecture=base_architecture)

def fusion_architecture():
    import torch
    from torch import nn

    Base = a.architecture()

    class Fusion(Base):
        def __init__(self, arm, diagnostic):
            super().__init__()
            self.arm = arm

            self.register_buffer(
                "diagnostic",
                torch.as_tensor(
                    np.array(diagnostic, copy=True),
                    dtype=torch.bool,
                ).reshape(1, 71, 1),
            )

            if arm in ("static_gate", "dynamic_gate"):
                self.gate_bias = nn.Parameter(
                    torch.zeros(1, 71, 1)
                )

            if arm == "dynamic_gate":
                self.gate_context = nn.Linear(96, 1, bias=False)
                nn.init.zeros_(self.gate_context.weight)

        def forward(self, m, t, pad, return_gate=False):
            # Preserve modality-specific attention normalization.
            morphology = self.morph_norm(m) + self.lead

            t = t.masked_fill(pad.unsqueeze(-1), 0)
            temporal = self.time_projection(t)
            temporal = temporal + self.position[:, :t.shape[1]]
            temporal = self.temporal(
                temporal, src_key_padding_mask=pad
            )

            q = self.query.expand(len(m), -1, -1)

            hm, _ = self.attention(
                q, morphology, morphology,
                need_weights=False,
            )

            ht, _ = self.attention(
                q, temporal, temporal,
                key_padding_mask=pad,
                need_weights=False,
            )

            if self.arm == "separate":
                gate = torch.full_like(hm[..., :1], .5)

            elif self.arm == "static_gate":
                gate = torch.sigmoid(
                    self.gate_bias
                ).expand(len(m), -1, -1)

            elif self.arm == "dynamic_gate":
                context = torch.cat([hm, ht], dim=-1)
                gate = torch.sigmoid(
                    self.gate_bias + self.gate_context(context)
                )

            elif self.arm == "category_gate":
                gate = (
                    (~self.diagnostic).to(hm.dtype) * .5
                ).expand(len(m), -1, -1)

            else:
                raise ValueError(self.arm)

            fused = (1.-gate)*hm + gate*ht
            h = self.norm(q + fused)
            logits = (h*self.weight).sum(-1) + self.bias

            if return_gate:
                return logits, gate.squeeze(-1)

            return logits

    return Fusion


fusion = SimpleNamespace(architecture=fusion_architecture)

def timing_features(peaks):
    peaks = np.asarray(peaks)

    check(
        peaks.ndim == 1
        and len(peaks) > 0
        and np.issubdtype(peaks.dtype, np.integer)
        and peaks[0] >= 90
        and peaks[-1] <= 3402
        and np.all(np.diff(peaks.astype(np.int64)) > 0),
        "Invalid QRS sequence"
    )

    n = len(peaks)
    t = peaks.astype(np.float64) / 360

    x = np.full((n, len(NAMES)), np.nan)
    x[:, 5] = t

    if n > 1:
        rr = np.diff(peaks.astype(np.int64)) / 360
        median = np.median(rr)

        x[1:, 0] = rr
        x[:-1, 1] = rr
        x[:, 3] = median
        x[1:, 4] = np.log(rr / median)

    if n > 2:
        x[1:-1, 2] = np.diff(rr)

    return x


timing = SimpleNamespace(temporal=timing_features, NAMES=NAMES)

def cols(codes, wanted):
    return np.array([
        np.flatnonzero(
            np.asarray(codes).astype(str) == c
        ).item()
        for c in wanted
    ])


def eq(a, b):
    np.testing.assert_array_equal(a, b)


def rhythm_architecture(torch):
    nn = torch.nn

    class Head(nn.Module):
        def __init__(self):
            super().__init__()

            self.identity = nn.Parameter(
                torch.randn(5, 16)*.1
            )

            self.key = nn.Linear(2, 16, bias=False)

            self.query = nn.Parameter(
                torch.randn(4, 16)*.1
            )

            # Zero initialization preserves original logits.
            self.coeff = nn.Parameter(
                torch.zeros(4, 5, 3)
            )

        def forward(self, x):
            z, missing = x.unbind(-1)

            key = torch.tanh(
                self.key(x)+self.identity
            )

            weights = torch.softmax(
                torch.einsum(
                    "bfi,ci->bcf", key, self.query,
                )/4.,
                dim=-1,
            )

            basis = torch.stack([
                z.clamp_min(0),
                (-z).clamp_min(0),
                missing,
            ], dim=-1)

            value = torch.einsum(
                "bfk,cfk->bcf", basis, self.coeff,
            )

            terms = weights*value

            return terms.sum(-1), terms

    return Head


def rhythm_physical(t):
    off = t["offsets"]
    names = t["feature_names"].astype(str)
    x = t["physical"]
    obs = t["observed"].astype(bool)

    require(
        off[0] == 0
        and len(off) == len(t["ecg_id"]) + 1
        and np.all(np.diff(off) > 0),
        "Offsets",
    )
    require(
        x.shape == obs.shape == (off[-1], len(names)),
        "Timing dimensions",
    )

    j, k = cols(names, ["previous_rr_s", "following_rr_s"])
    v = np.full((len(off)-1, 5), np.nan)

    for i, (a, b) in enumerate(zip(off[:-1], off[1:])):
        p = x[a:b, j]
        m = obs[a:b, j]
        q = x[a:b, k]
        n = obs[a:b, k]

        require(not m[0] and not n[-1], "Boundary masks")
        eq(m[1:], n[:-1])

        np.testing.assert_allclose(
            p[1:][m[1:]], q[:-1][n[:-1]],
            atol=1e-7, rtol=1e-6,
        )

        r = p[m]
        require(
            np.isfinite(r).all() and np.all(r > 0),
            "RR validity",
        )

        v[i, 0] = b-a

        if len(r):
            med = np.median(r)
            v[i, 1] = 60/med
            v[i, 4] = np.mean(r < .8*med)

        if len(r) >= 2:
            v[i, 2] = np.std(r)/np.mean(r)
            pair = m[1:] & m[:-1]

            if pair.any():
                v[i, 3] = np.sqrt(np.mean(
                    (p[1:][pair]-p[:-1][pair])**2
                ))

    return v


temporal = SimpleNamespace(architecture=rhythm_architecture, physical=rhythm_physical)

def atrial_decode(x,t):
    # Input shape: beat, lead, component, field.
    require(x.shape[-2:] == (10,3), "Tensor block shape")
    require(
        np.isfinite(x).all() and np.all(x[...,2] > 0),
        "Invalid CDF spread"
    )

    c = ndtr((t-x[...,1,None])/x[...,2,None])
    c[...,8:,:] = 1-c[...,8:,:]
    c *= (x[...,0]*SIGNS)[...,None]

    return c[...,:2,:].sum(-2), c.sum(-2)


def measure(p,full):
    d = np.diff(p,axis=-1)
    e = d*d
    total = e.sum(-1)
    mid = (W[:-1]+W[1:])*.5

    centroid = np.divide(
        (e*mid).sum(-1),
        total,
        out=np.full_like(total,np.nan),
        where=total > 1e-16
    )

    width = np.sqrt(np.divide(
        (e*(mid-centroid[...,None])**2).sum(-1),
        total,
        out=np.full_like(total,np.nan),
        where=total > 1e-16
    ))

    delta = (
        p[...,W >= -100].mean(-1)
        - p[...,W <= -180].mean(-1)
    )

    return np.stack([
        np.ptp(p,axis=-1),
        centroid,
        width,
        delta,
        np.ptp(full,axis=-1)
    ],axis=-1)


def summarize(p,b,rr,obs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore",RuntimeWarning)
        med = np.nanmedian(b,axis=0)

    span = b[...,0]
    mad = np.median(abs(span-med[None,:,0]),axis=0)

    shape = p-p.mean(-1,keepdims=True)
    template = np.median(shape,axis=0)

    den = (
        np.linalg.norm(shape,axis=-1)
        * np.linalg.norm(template,axis=-1)
    )

    cos = np.divide(
        (shape*template).sum(-1),
        den,
        out=np.full_like(den,np.nan),
        where=den > 1e-12
    )

    validcos = np.isfinite(cos).sum(0)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore",RuntimeWarning)
        coherence = np.nanmedian(cos,axis=0)

    coherence = np.where(
        validcos >= 3,
        np.clip(coherence,-1,1),
        np.nan
    )

    delta = np.full(12,np.nan)

    if obs.sum() >= 3:
        short = obs & (rr < .8*np.median(rr[obs]))
        regular = obs & ~short

        if short.any() and regular.sum() >= 2:
            delta = (
                np.median(span[short],axis=0)
                - np.median(span[regular],axis=0)
            )

    return np.column_stack([med,mad,coherence,delta])


atrial = SimpleNamespace(decode=atrial_decode, measure=measure, summarize=summarize, LEADS=LEADS, COMP=COMP, FIELDS=FIELDS, T=T, W=W)

SEEDS = (44, 45, 46)

NATIVE = 71

EXPANDED = 92

def require(condition, message):
    if not condition:
        raise ValueError(message)

def load_checkpoint(path):
    return torch.load(
        path,
        map_location="cpu",
        weights_only=True,
    )

def restore(module, state):
    module.load_state_dict(state, strict=True)
    return module.eval().requires_grad_(False)

class QRSAttention(nn.Module):
    """Statement-specific attention over twelve QRS lead measurements."""

    def __init__(self):
        super().__init__()

        self.query = nn.Parameter(torch.zeros(4, 71, 4))
        self.lead = nn.Parameter(torch.zeros(4, 12, 4))
        self.key = nn.Linear(2, 16, bias=False)
        self.value = nn.Parameter(torch.zeros(4, 12, 2, 4))
        self.read = nn.Parameter(torch.zeros(4, 71, 4))

    def forward(self, x):
        keys = (
            self.key(x)
            .reshape(-1, 12, 4, 4)
            .transpose(1, 2)
            + self.lead
        )

        attention = (
            (self.query @ keys.transpose(-1, -2)) / 2
        ).softmax(-1)

        values = (
            x[:, None, :, :, None] * self.value
        ).sum(-2)

        return (
            (attention @ values) * self.read
        ).sum((1, 3))

class AtrialAttention(nn.Module):
    """Lead-major attention over 96 atrial morphology coordinates."""

    def __init__(self):
        super().__init__()

        self.lead = nn.Parameter(torch.zeros(12, 16))
        self.feature = nn.Parameter(torch.zeros(8, 16))
        self.query = nn.Parameter(torch.zeros(4, 16))
        self.key = nn.Linear(2, 16, bias=False)
        self.coeff = nn.Parameter(torch.zeros(4, 96, 3))

    def forward(self, x):
        x = x.reshape(-1, 96, 2)
        z, missing = x.unbind(-1)

        identity = (
            self.lead[:, None] + self.feature[None, :]
        ).reshape(96, 16)

        keys = torch.tanh(self.key(x) + identity)

        weights = torch.softmax(
            torch.einsum(
                "bfi,ci->bcf", keys, self.query
            ) / 4.,
            dim=-1,
        )

        basis = torch.stack(
            [
                z.clamp_min(0),
                (-z).clamp_min(0),
                missing,
            ],
            dim=-1,
        )

        terms = weights * torch.einsum(
            "bfk,cfk->bcf", basis, self.coeff
        )

        return terms.sum(-1), terms

def condition(values, center, scale):
    """Apply training-derived robust normalization and missingness."""

    require(
        torch.isfinite(center).all()
        and torch.isfinite(scale).all()
        and (scale > 0).all(),
        "Invalid physiological normalization",
    )

    require(
        not torch.isinf(values).any(),
        "Infinite physiological measurement",
    )

    valid = torch.isfinite(values)

    z = torch.asinh(
        (torch.where(valid, values, center) - center)
        / scale
    )

    return torch.stack(
        [z, ~valid], dim=-1
    ).float()

def capture(layer, function):
    """Recover the representation used by an existing readout."""

    outputs = []

    handle = layer.register_forward_hook(
        lambda module, inputs, result: outputs.append(result)
    )

    try:
        result = function()
    finally:
        handle.remove()

    require(
        len(outputs) == 1,
        "Unexpected representation capture",
    )

    return result, outputs[0]

def read_record(path, expected_id=None, expected_peaks=None):
    """Read a fitted twelve-lead TCG recording in canonical lead order."""

    with np.load(path, allow_pickle=False) as z:
        key = "ecg_id" if "ecg_id" in z else "record_id"
        ecg_id = int(z[key].item())

        require(
            expected_id is None or ecg_id == expected_id,
            "ECG identity mismatch",
        )

        names = [
            str(v).upper() for v in z["leads"]
        ]

        require(
            len(names) == len(set(names)) == 12,
            "Invalid lead inventory",
        )

        order = [
            names.index(lead.upper())
            for lead in atrial.LEADS
        ]

        components = (
            "components" if "components" in z
            else "component_names"
        )

        fields = (
            "fields" if "fields" in z
            else "field_names"
        )

        np.testing.assert_array_equal(
            z[components].astype(str), atrial.COMP
        )

        np.testing.assert_array_equal(
            z[fields].astype(str), atrial.FIELDS
        )

        if "sampling_hz" in z:
            require(
                float(z["sampling_hz"].item()) == 360,
                "Unexpected sampling frequency",
            )

        require(z["converged"].all(), "Nonconverged tensor")

        x = z["tensor"][order].astype(np.float64)
        baseline = z["baseline_mV"][order].astype(np.float64)
        peaks = z["qrs_samples"]

    if expected_peaks is not None:
        np.testing.assert_array_equal(peaks, expected_peaks)

    n = len(peaks)

    require(
        1 <= n <= 33
        and x.shape == (12, 10, 3, n)
        and baseline.shape == (12, n),
        "Invalid recording dimensions",
    )

    require(
        np.isfinite(x).all()
        and np.isfinite(baseline).all()
        and (x[:, :, 2] > 0).all(),
        "Invalid physical parameters",
    )

    return ecg_id, x, baseline, peaks

def measurements(record, stats):
    """Derive all physiological inputs from fitted beats and QRS anchors."""

    _, x, baseline, peaks = record

    raw = ac.encode_beats(
        np.ascontiguousarray(x.transpose(0, 3, 1, 2)),
        baseline,
    )

    center, scale = stats["morph"]

    morphology = np.clip(
        (raw - center) / scale, -10, 10
    ).astype(np.float32)

    physical = timing.temporal(peaks)
    observed = np.isfinite(physical)

    center, scale = stats["time"]

    time = np.concatenate(
        [
            np.where(
                observed,
                (physical - center) / scale,
                0.,
            ),
            observed,
        ],
        axis=1,
    ).astype(np.float32)

    rhythm = temporal.physical({
        "offsets": np.array([0, len(peaks)]),
        "ecg_id": np.array([0]),
        "feature_names": np.array(timing.NAMES),
        "physical": physical,
        "observed": observed,
    })[0]

    block = x.transpose(3, 0, 1, 2)

    p, full = atrial.decode(block, atrial.W)

    # Preserve the original U12-A measurement precision.
    afib = atrial.summarize(
        p,
        atrial.measure(p, full),
        physical[:, 0],
        observed[:, 0],
    ).astype(np.float32).astype(np.float64)

    times = atrial.T[
        (atrial.T >= -80) & (atrial.T <= 80)
    ]

    _, waveform = atrial.decode(block, times)

    qrs = waveform[..., times >= -60]

    reference = waveform[..., times < -60].mean(
        axis=-1, keepdims=True
    )

    beat = np.stack(
        [
            np.ptp(qrs, axis=-1),
            np.sqrt(
                np.mean((qrs - reference) ** 2, axis=-1)
            ),
        ],
        axis=-1,
    )

    median = np.median(
        beat.astype(stats["qrs_precision"]),
        axis=0,
    ).astype(stats["median_precision"])

    center, scale = stats["qrs"]

    qrs_features = (
        (np.arcsinh(median) - center) / scale
    ).astype(np.float32)

    require(
        np.isfinite(morphology).all()
        and np.isfinite(time).all()
        and np.isfinite(qrs_features).all(),
        "Invalid model inputs",
    )

    return morphology, time, qrs_features, afib, rhythm

def collate(rows):
    lengths = np.array([len(row[0]) for row in rows])

    pad = (
        np.arange(lengths.max())[None, :]
        >= lengths[:, None]
    )

    x = np.zeros((*pad.shape, 12, 40), np.float32)
    t = np.zeros((*pad.shape, 12), np.float32)

    for i, (morphology, time, *_) in enumerate(rows):
        x[i, :lengths[i]] = morphology
        t[i, :lengths[i]] = time

    physical = [
        np.stack(column)
        for column in list(zip(*rows))[2:]
    ]

    return tuple(
        torch.from_numpy(v)
        for v in (x, t, pad, *physical)
    )

class PhysiologicalTransformer:
    """One frozen joint encoder, fusion model and physiological branches."""

    def __init__(self, state, codes):
        self.codes = codes

        self.encoder = restore(
            ac.HierarchicalTransformer("H_physiological"),
            state["encoder"],
        )

        diagnostic = (
            state["fusion"]["diagnostic"]
            .reshape(-1)
            .numpy()
        )

        self.fusion = restore(
            fusion.architecture()(
                "category_gate", diagnostic
            ),
            state["fusion"],
        )

        self.qrs = restore(QRSAttention(), state["qrs"])
        self.afib = restore(AtrialAttention(), state["af"])

        self.stach = restore(
            temporal.architecture(torch)(),
            state["st"],
        )

        self.norm = state["norm"]

        self.mapping = [
            (codes.index(c), state["local"][c].index(c))
            for c in ("AFIB", "STACH")
        ]

        self.stage = state["staging"]
        self.clip = float(state["staging_clip"])

        require(
            self.clip > 0
            and np.isfinite(self.clip)
            and (self.stage["scale"] > 0).all(),
            "Invalid staging normalization",
        )

        parents = []
        acute = []

        for code in codes[NATIVE:]:
            parent, suffix = code.rsplit("_", 1)

            require(suffix in ("AC", "OLD"), code)

            parents.append(codes[:NATIVE].index(parent))
            acute.append(suffix == "AC")

        np.testing.assert_array_equal(
            self.stage["parents"].numpy(), parents
        )

        np.testing.assert_array_equal(
            self.stage["acute"].numpy(), acute
        )

    @torch.inference_mode()
    def __call__(self, x, time, pad, qrs, afib, stach):
        _, tokens = capture(
            self.encoder.norm,
            lambda: self.encoder(x, ~pad),
        )

        raw, hidden = capture(
            self.fusion.norm,
            lambda: self.fusion(tokens, time, pad),
        )

        delta = self.qrs(qrs).double()

        atrial_shift, _ = self.afib(
            condition(afib, *self.norm["AFIB"])
        )

        temporal_shift, _ = self.stach(
            condition(stach, *self.norm["STACH"])
        )

        # Only the designated local readout enters each native statement.
        for (global_i, local_i), values in zip(
            self.mapping,
            (atrial_shift, temporal_shift),
        ):
            delta[:, global_i] += values[:, local_i].double()

        native = torch.sigmoid(raw.double() + delta)

        s = self.stage
        parents = s["parents"]

        standardized = (
            hidden[:, parents].double() - s["center"]
        ) / s["scale"]

        stage = torch.sigmoid(
            nn.functional.linear(
                standardized.clamp(-self.clip, self.clip),
                s["projection.weight"],
                s["projection.bias"],
            )
        ).squeeze(-1)

        children = native[:, parents] * torch.where(
            s["acute"], stage, 1 - stage
        )

        require(
            ((children >= 0)
             & (children <= native[:, parents])).all(),
            "Hierarchical probability bounds",
        )

        result = torch.cat([native, children], dim=1)

        return (
            raw.numpy(),
            delta.numpy(),
            stage.numpy(),
            result.numpy(),
        )

class PhysiologicalEnsemble:
    """Three-member inference with hierarchical score composition."""

    def __init__(self, bundle):
        require(
            bundle["format"] == "tcg-u19-v1"
            and tuple(bundle["seeds"]) == SEEDS,
            "Invalid inference bundle",
        )

        self.codes = bundle["codes"]

        require(
            len(self.codes) == len(set(self.codes)) == EXPANDED,
            "Invalid statement vocabulary",
        )

        self.stats = {
            key: (
                tuple(a.numpy() for a in value)
                if isinstance(value, tuple)
                else value
            )
            for key, value in bundle["stats"].items()
        }

        self.members = [
            PhysiologicalTransformer(
                bundle["members"][seed], self.codes
            )
            for seed in SEEDS
        ]

        self.pairs = [
            (
                self.codes.index(code[:-3]),
                j,
                self.codes.index(code[:-3] + "_OLD"),
            )
            for j, code in enumerate(self.codes)
            if j >= NATIVE
            and code.endswith("_AC")
            and code[:-3] + "_OLD" in self.codes
        ]

        require(len(self.pairs) == 9, "Stage pair inventory")

    @classmethod
    def from_checkpoint(cls, path):
        return cls(load_checkpoint(Path(path)))

    def __call__(self, records):
        require(len(records) > 0, "Empty batch")

        batch = collate([
            measurements(record, self.stats)
            for record in records
        ])

        outputs = [model(*batch) for model in self.members]

        result = {
            name: np.stack(values)
            for name, values in zip(
                ("native_logits", "corrections", "acute", "members"),
                zip(*outputs),
            )
        }

        for name, value in result.items():
            require(
                np.isfinite(value).all(),
                f"Nonfinite {name}",
            )

        p = result["members"]

        require(
            p.shape == (3, len(records), EXPANDED)
            and ((p >= 0) & (p <= 1)).all(),
            "Invalid member probabilities",
        )

        for parent, acute, old in self.pairs:
            np.testing.assert_allclose(
                p[..., acute] + p[..., old],
                p[..., parent],
                atol=1e-12,
                rtol=0,
            )

        result["enhanced"] = p.mean(axis=0)

        return result
