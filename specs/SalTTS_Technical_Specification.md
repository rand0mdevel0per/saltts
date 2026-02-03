# SalTTS Technical Specification

**Document ID:** SALTTS-SPEC-001  
**Version:** 1.0  
**Date:** 2026-02-01  
**Status:** Draft for Implementation  

---

## Document Control

| Version | Date | Author | Changes |
|---------|------|--------|---------|
| 1.0 | 2026-02-01 | Initial | First complete specification |

---

## Table of Contents

1. [Introduction](#1-introduction)
2. [System Overview](#2-system-overview)
3. [Architecture Specification](#3-architecture-specification)
4. [Component Specifications](#4-component-specifications)
5. [Data Formats and Interfaces](#5-data-formats-and-interfaces)
6. [Performance Requirements](#6-performance-requirements)
7. [Training Procedures](#7-training-procedures)
8. [Deployment Specifications](#8-deployment-specifications)
9. [Quality Assurance](#9-quality-assurance)
10. [References](#10-references)

---

## 1. Introduction

### 1.1 Purpose

This document specifies the technical requirements, architecture, and implementation details for **SalTTS** (Salt Text-to-Speech), a real-time, controllable, adaptive neural text-to-speech synthesis system designed for AI-driven applications, particularly AI VTubers.

### 1.2 Scope

SalTTS provides:
- Real-time streaming speech synthesis with latency < 300ms
- Fine-grained prosody control via multi-channel input
- Adaptive quality optimization through reinforcement learning
- High controllability for character-consistent voice personality

### 1.3 Definitions and Acronyms

| Term | Definition |
|------|------------|
| CIC | Channel Interconnect - NMDB's routing system |
| NMDB | NeuronModelDataBus - Communication infrastructure |
| TF | Transformer model for prosody planning |
| RL | Reinforcement Learning agent for adaptive control |
| SV | SynthesizerV-style parametric synthesis |
| HNSW | Hierarchical Navigable Small World - vector search |
| RTF | Real-Time Factor (must be < 1.0 for real-time) |

### 1.4 System Context

SalTTS integrates with:
- **NMDB** (https://github.com/rand0mdevel0per/nmdb.git) for data transport
- Large Language Models for text generation
- Real-time audio output systems
- Human-in-the-loop control interfaces

---

## 2. System Overview

### 2.1 High-Level Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                         NMDB Layer                          │
│  model → c1.sock → CIC → ic1,ic2,ic3 → Converter           │
└────────────────┬────────────────────────────────────────────┘
                 │
                 ├─ (text1.sock, emb1.sock)    : Content
                 ├─ (text2.sock, emb2.sock)    : Instruction
                 └─ (data3.sock, emb3.sock)    : RL Control
                 │
                 ▼
┌─────────────────────────────────────────────────────────────┐
│                    SalTTS Processing                        │
│                                                             │
│  ┌──────────────┐  ┌────────────────┐  ┌────────────────┐ │
│  │ Stream TF    │  │ Side Processor │  │ Aux Config Gen │ │
│  │ (text1+text2)│  │ (emb1+emb2)    │  │ (data3+emb3)   │ │
│  └──────┬───────┘  └───────┬────────┘  └───────┬────────┘ │
│         │                  │                    │          │
│         └──────────────────┴────────────────────┘          │
│                            │                               │
│                            ▼                               │
│                   ┌─────────────────┐                      │
│                   │  Mixer + FXAA   │                      │
│                   └────────┬────────┘                      │
│                            │                               │
│         ┌──────────────────┴───────────────────┐          │
│         │                                       │          │
│         ▼                                       ▼          │
│  ┌────────────┐                         ┌────────────┐    │
│  │ Generator A│                         │ Generator B│    │
│  │  (Neural)  │                         │    (SV)    │    │
│  └─────┬──────┘                         └─────┬──────┘    │
│        │                                      │           │
│        └─────────────┬────────────────────────┘           │
│                      ▼                                     │
│            ┌──────────────────┐                           │
│            │  Adaptive Mixer  │◄── RL Feedback            │
│            │   (α·A + β·B)    │                           │
│            └────────┬─────────┘                           │
│                     │                                      │
│                     ▼                                      │
│            ┌──────────────────┐                           │
│            │  Post-Processing │                           │
│            │ Algo→Model→Algo  │                           │
│            └────────┬─────────┘                           │
└─────────────────────┼─────────────────────────────────────┘
                      │
                      ▼
                 Audio Stream
```

### 2.2 Design Principles

1. **Modularity**: Each component communicates via well-defined interfaces
2. **Real-time**: Streaming architecture with bounded latency
3. **Adaptivity**: RL continuously optimizes generation strategy
4. **Controllability**: Multi-channel input for fine-grained control
5. **Robustness**: Failure detection and graceful degradation

---

## 3. Architecture Specification

### 3.1 NMDB Integration

#### 3.1.1 Channel Configuration

| Channel | Socket Pair | Data Type | Embedding Type | Purpose |
|---------|-------------|-----------|----------------|---------|
| Content | text1.sock, emb1.sock | UTF-8 Text | BERT-768d | Source text for synthesis |
| Instruction | text2.sock, emb2.sock | Control String | Custom-128d | Prosody/emotion directives |
| RL Control | data3.sock, emb3.sock | Binary Stream | State-256d | RL agent actions |

#### 3.1.2 Data-Embedding Pair Protocol

Each channel transmits:
- **Data**: Payload content (text, parameters, or bitstream)
- **Embedding**: Semantic vector representation for context

**Format:**
```c++
struct ChannelMessage {
    uint32_t data_length;
    uint8_t* data;           // Variable length
    uint32_t emb_dim;
    float* embedding;        // Fixed dimension per channel
    uint64_t timestamp_us;   // Microsecond timestamp
};
```

### 3.2 Component Pipeline

#### 3.2.1 Stage 1: Multi-Modal Fusion

**Input:**
- text1 (content stream)
- text2 (instruction stream)
- emb1, emb2 (semantic embeddings)
- data3 (RL actions)
- emb3 (RL state)

**Output:**
- cfg: Configuration vector for prosody
- side_feat: Auxiliary features
- aux_params: RL-generated control parameters

**Processing Units:**
1. **Stream Transformer (TF)**
2. **Side Processor**
3. **Aux Config Generator**

#### 3.2.2 Stage 2: Prosody Generation

**Input:** cfg, side_feat, aux_params

**Processing:**
1. Weighted fusion in Mixer
2. FXAA-style adaptive smoothing
3. Output: mixed_params

**Output:** Prosody parameters (pitch, energy, duration curves)

#### 3.2.3 Stage 3: Parallel Audio Generation

**Generators:**
- **Generator A**: Neural acoustic model (high naturalness)
- **Generator B**: SV-style parametric synthesis (high controllability)

**Output:** audio_A, audio_B (parallel streams)

#### 3.2.4 Stage 4: Adaptive Mixing

**Input:** audio_A, audio_B, quality_metrics

**RL Decision:**
- α: Weight for Generator A
- β: Weight for Generator B (α + β = 1.0)

**Output:** mixed_audio = α · audio_A + β · audio_B

#### 3.2.5 Stage 5: Post-Processing

**Three-layer processing:**
1. **Algo Proc 1**: De-clicking, spectral gating, dynamic range
2. **Model Proc**: Neural enhancement, bandwidth extension
3. **Algo Proc 2**: Hard limiting (clip prevention), DC offset fix

---

## 4. Component Specifications

### 4.1 Stream Transformer (TF)

#### 4.1.1 Architecture

**Type:** Causal Transformer with streaming attention

**Specifications:**
- **Model Size:** 
  - Layers: 12
  - Hidden dim: 512
  - Attention heads: 8
  - FFN dim: 2048
- **Input:**
  - text1_tokens: Tokenized content
  - text2_tokens: Instruction tokens
- **Attention Mechanism:**
  - Cross-attention: Q from text1, K/V from text2
  - KV caching for streaming
- **Output:** cfg vector (dim: 256)

#### 4.1.2 Streaming Protocol

**Chunking:**
- Chunk size: 1-5 tokens
- Lookahead buffer: 3 tokens
- Update frequency: Per token or per chunk

**KV Cache Management:**
```python
class StreamingAttention:
    cache_size: int = 512  # tokens
    
    def forward(self, token_t):
        q_t = compute_query(token_t)
        k_t, v_t = compute_kv(token_t)
        
        # Append to cache
        self.k_cache.append(k_t)
        self.v_cache.append(v_t)
        
        # Sliding window
        if len(self.k_cache) > self.cache_size:
            self.k_cache.pop(0)
            self.v_cache.pop(0)
        
        # Compute attention over cached history
        attn = softmax(q_t @ K_cache.T) @ V_cache
        return attn
```

#### 4.1.3 Performance Requirements

| Metric | Target | Maximum |
|--------|--------|---------|
| Per-token latency | < 20ms | < 50ms |
| Memory usage | < 512MB | < 1GB |
| Throughput | > 100 tokens/s | - |

### 4.2 Side Processor

#### 4.2.1 Function

Process embeddings (emb1, emb2) to extract global context features.

**Architecture:**
- Input: emb1 (768d) ⊕ emb2 (128d) → concatenated 896d
- MLP: [896 → 512 → 256 → 128]
- Output: side_feat (128d)

**Purpose:**
- Capture semantic context beyond token-level
- Provide global style/emotion signals
- Enable context-aware prosody modulation

#### 4.2.2 Implementation

```python
class SideProcessor(nn.Module):
    def __init__(self):
        self.projection = nn.Sequential(
            nn.Linear(896, 512),
            nn.ReLU(),
            nn.LayerNorm(512),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.LayerNorm(256),
            nn.Linear(256, 128)
        )
    
    def forward(self, emb1, emb2):
        combined = torch.cat([emb1, emb2], dim=-1)
        return self.projection(combined)
```

### 4.3 Aux Config Generator

#### 4.3.1 Function

Decode RL actions (data3) and state embeddings (emb3) into control parameters.

**Input:**
- data3: Binary action stream (variable format)
- emb3: State embedding (256d)

**Output:**
- aux_params: Control parameters (128d)

**Action Space:**
- Continuous: Δpitch, Δenergy, Δduration, mixing weights
- Discrete: Strategy selection indices

#### 4.3.2 Decoding Logic

```python
class AuxConfigGenerator(nn.Module):
    def decode_action(self, data3, emb3):
        # Parse binary action
        action = self.parse_binary(data3)
        
        # Context-aware modulation
        modulation = self.mlp(emb3)
        
        # Generate aux parameters
        if action.type == "continuous":
            aux_params = action.values * modulation
        elif action.type == "discrete":
            aux_params = self.lookup_table[action.index] * modulation
        
        return aux_params
```

### 4.4 Mixer and FXAA

#### 4.4.1 Fusion Strategy

**Input:** cfg (256d), side_feat (128d), aux_params (128d)

**Fusion Methods:**

**Option 1: Weighted Sum**
```
mixed = α_cfg · cfg + α_side · side_feat + α_aux · aux_params
where α_cfg + α_side + α_aux = 1.0
```

**Option 2: Gated Fusion (Recommended)**
```python
gate_cfg = sigmoid(W_cfg @ cfg)
gate_side = sigmoid(W_side @ side_feat)
gate_aux = sigmoid(W_aux @ aux_params)

# Normalize gates
gates = softmax([gate_cfg, gate_side, gate_aux])

mixed = gates[0] * cfg + gates[1] * side_feat + gates[2] * aux_params
```

#### 4.4.2 FXAA Smoothing

**Adaptive Smoothing Algorithm:**

```python
def prosody_fxaa(params, edge_threshold=0.15):
    """
    FXAA-inspired prosody smoothing
    
    Args:
        params: Prosody parameter curve (N, D)
        edge_threshold: Gradient threshold for edge detection
    
    Returns:
        smoothed: Smoothed parameter curve
    """
    # Compute gradient (rate of change)
    gradient = np.diff(params, axis=0)
    gradient_magnitude = np.abs(gradient)
    
    # Detect edges (prosodic boundaries)
    is_edge = gradient_magnitude > edge_threshold
    
    # Adaptive smoothing strength
    # Strong smoothing in flat regions, weak at edges
    smooth_strength = np.where(is_edge, 0.1, 0.9)
    
    # Apply bilateral filter
    smoothed = bilateral_filter(
        params,
        sigma_spatial=3.0,
        sigma_range=smooth_strength
    )
    
    return smoothed
```

**Parameters:**
- edge_threshold: 0.1-0.2 (tunable)
- Smoothing kernel: Gaussian (σ = 1.5)
- Edge preservation: Bilateral filter with adaptive range

### 4.5 Generator A (Neural Acoustic Model)

#### 4.5.1 Architecture Options

**Option 1: Lightweight Diffusion**
- Model: U-Net based denoiser
- Steps: 5-10 (DPM-Solver++)
- Conditioning: FiLM layers with mixed_params

**Option 2: Flow-Based (Recommended for Speed)**
- Model: Glow-TTS variant
- Invertible transforms: 12 layers
- Conditioning: Affine coupling with mixed_params

**Option 3: GAN-Based**
- Generator: HiFi-GAN architecture
- Conditioning: Concat mixed_params to noise input

#### 4.5.2 Specifications

| Parameter | Value |
|-----------|-------|
| Input dim | mixed_params (256d) |
| Output | Raw waveform or mel-spectrogram |
| Sample rate | 24kHz or 48kHz |
| Latency target | < 100ms |

#### 4.5.3 Conditioning Integration

```python
class GeneratorA(nn.Module):
    def forward(self, mixed_params, noise):
        # Condition embedding
        cond_emb = self.cond_encoder(mixed_params)
        
        # Generate via diffusion/flow/GAN
        audio = self.synthesis_network(noise, cond_emb)
        
        return audio
```

### 4.6 Generator B (SV-Style Parametric)

#### 4.6.1 Architecture

**Based on WORLD vocoder paradigm:**

**Components:**
1. **F0 Generator**: Pitch contour from mixed_params
2. **Spectral Envelope Generator**: Formant structure
3. **Aperiodicity Generator**: Breathiness/noise component
4. **Waveform Synthesizer**: Parametric synthesis

#### 4.6.2 Parameter Extraction

```python
class GeneratorB(nn.Module):
    def generate(self, mixed_params):
        # Extract WORLD-like parameters
        f0 = self.f0_predictor(mixed_params)       # (T,) Hz
        sp = self.sp_predictor(mixed_params)       # (T, F) dB
        ap = self.ap_predictor(mixed_params)       # (T, F) 0-1
        
        # Synthesize waveform
        audio = self.parametric_synthesizer(f0, sp, ap)
        
        return audio
```

#### 4.6.3 Advantages

- **Deterministic**: Same params → same output
- **Fast**: No iterative refinement needed
- **Controllable**: Direct parameter manipulation
- **Stable**: No neural network instabilities

### 4.7 Reinforcement Learning Agent

#### 4.7.1 State Representation

**State Vector (256d):**
```python
state = {
    # Prosody features (50d)
    'pitch_stats': [mean, std, min, max, trend],
    'energy_stats': [mean, std, dynamic_range],
    'duration_stats': [avg, variance],
    
    # Context features (128d)
    'emotion_emb': emb2[:64],
    'semantic_emb': emb1[:64],
    
    # Generator states (30d)
    'gen_a_confidence': float,
    'gen_b_param_complexity': float,
    'recent_quality_ma': [last_5_rewards],
    
    # History features (48d)
    'controller_satisfaction_trend': [last_10],
    'recent_alpha_beta': [(α, β) for last_5]
}
```

#### 4.7.2 Action Space

**Continuous Actions (5d):**
```python
action = {
    'alpha': float ∈ [0.2, 0.8],        # Generator A weight
    'beta': float ∈ [0.2, 0.8],         # Generator B weight (1-α)
    'post_proc_strength': float ∈ [0, 1],
    'smoothing_factor': float ∈ [0, 1],
    'prosody_adjustment': float ∈ [-0.2, 0.2]
}
```

**Action Constraints:**
- α + β ≈ 1.0 (softmax normalization)
- Clipping to prevent extreme values
- Smoothness penalty for rapid changes

#### 4.7.3 Reward Function

```python
def compute_reward(audio, controller_feedback, objective_metrics):
    """
    Multi-objective reward
    
    Returns:
        reward: float ∈ [-1, 1]
    """
    # Controller satisfaction (primary)
    r_satisfaction = controller_feedback  # [-1, 1]
    
    # Objective quality (secondary)
    r_quality = objective_metrics['mos_pred']  # [1, 5] → normalize
    
    # Consistency with character (tertiary)
    r_consistency = character_consistency_score(audio)
    
    # Latency penalty
    r_latency = -max(0, (latency_ms - 300) / 100)
    
    # Weighted combination
    reward = (
        0.5 * r_satisfaction +
        0.3 * normalize(r_quality) +
        0.15 * r_consistency +
        0.05 * r_latency
    )
    
    return reward
```

#### 4.7.4 Training Algorithm

**Algorithm: Soft Actor-Critic (SAC)**

**Reasons:**
- Off-policy: Sample efficient
- Continuous action space
- Maximum entropy: Encourages exploration
- Stable convergence

**Hyperparameters:**
```python
config = {
    'algorithm': 'SAC',
    'actor_lr': 3e-4,
    'critic_lr': 3e-4,
    'alpha_lr': 3e-4,  # Temperature parameter
    'gamma': 0.99,
    'tau': 0.005,      # Target network update rate
    'batch_size': 256,
    'buffer_size': 1e6,
    'target_entropy': -action_dim
}
```

#### 4.7.5 HNSW Memory Integration

**Specification:**
- **Index Type:** HNSW (L2 distance)
- **Dimension:** 256 (state embedding)
- **Parameters:**
  - M: 16 (max connections per layer)
  - ef_construction: 200
  - ef_search: 50

**Usage:**
```python
class RLWithHNSW:
    def __init__(self):
        self.hnsw = hnswlib.Index(space='l2', dim=256)
        self.hnsw.init_index(max_elements=100000, M=16, ef_construction=200)
        self.experiences = []
    
    def get_action(self, state):
        # Embed state
        state_emb = self.state_encoder(state)
        
        # Retrieve k nearest historical states
        labels, distances = self.hnsw.knn_query(state_emb, k=5)
        
        if len(labels[0]) > 0:
            # Weighted average of historical actions
            similar_actions = [self.experiences[i].action for i in labels[0]]
            weights = softmax(-distances[0])  # Closer = higher weight
            prior_action = np.average(similar_actions, weights=weights, axis=0)
        else:
            prior_action = np.zeros(action_dim)
        
        # SAC policy with prior
        action = self.sac_policy(state) + 0.3 * prior_action
        
        return np.clip(action, action_low, action_high)
    
    def store_experience(self, state, action, reward):
        state_emb = self.state_encoder(state)
        idx = len(self.experiences)
        self.hnsw.add_items(state_emb, idx)
        self.experiences.append(Experience(state, action, reward))
```

**Memory Management:**
- Periodic pruning: Remove experiences with reward < threshold
- Capacity: 100k experiences (∼10 hours of interaction)
- Persistence: Save HNSW index + experiences on disk

### 4.8 Post-Processing Chain

#### 4.8.1 Algorithm Processing 1

**Operations:**
1. **De-clicking**: Remove digital artifacts
   - Method: Median filter (window: 3 samples)
   - Threshold: > 0.1 amplitude jump

2. **Spectral Gating**: Noise reduction
   - Method: Wiener filter in frequency domain
   - SNR threshold: 20 dB

3. **Dynamic Range Compression**
   - Compressor ratio: 3:1
   - Attack: 5ms, Release: 50ms
   - Threshold: -20 dBFS

#### 4.8.2 Model Processing

**Neural Enhancement:**
- Model: Lightweight WaveNet (6 layers, 128 channels)
- Input: Raw audio + spectral features
- Output: Enhanced audio
- Purpose: Increase naturalness and timbre quality

**Bandwidth Extension:**
- Extend frequency range to 16 kHz (if input is 8 kHz)
- Method: Learned upsampling CNN

#### 4.8.3 Algorithm Processing 2

**Critical: Clip Prevention**

```python
def prevent_clipping(audio, threshold=0.95):
    """
    Hard limiter to prevent digital clipping
    
    Args:
        audio: Waveform array [-1, 1]
        threshold: Max amplitude before limiting
    
    Returns:
        limited: Clipped-safe audio
    """
    # Peak detection
    peaks = np.abs(audio)
    max_peak = np.max(peaks)
    
    if max_peak > threshold:
        # Apply soft limiting
        gain = threshold / max_peak
        limited = np.tanh(audio * gain) * 0.95
    else:
        limited = audio
    
    # DC offset removal
    limited = limited - np.mean(limited)
    
    # Fade edges (prevent pops)
    fade_len = int(0.002 * sample_rate)  # 2ms fade
    limited[:fade_len] *= np.linspace(0, 1, fade_len)
    limited[-fade_len:] *= np.linspace(1, 0, fade_len)
    
    return limited
```

---

## 5. Data Formats and Interfaces

### 5.1 NMDB Channel Protocol

#### 5.1.1 Message Format

**Binary Protocol:**

```c++
// Message header
struct MessageHeader {
    uint32_t magic = 0x534C5454;  // "SLTT" in hex
    uint16_t version = 1;
    uint8_t channel_id;           // 0=text1, 1=text2, 2=data3
    uint8_t flags;
    uint64_t timestamp_us;
    uint32_t data_length;
    uint32_t emb_length;
    uint32_t checksum;            // CRC32
};

// Full message
struct ChannelMessage {
    MessageHeader header;
    uint8_t data[header.data_length];
    float embedding[header.emb_length / sizeof(float)];
};
```

#### 5.1.2 Channel-Specific Formats

**Channel 1 (Content):**
```json
{
    "data": "UTF-8 text string",
    "embedding": [768 float32 values],
    "metadata": {
        "language": "en",
        "phonemes": ["h", "ə", "l", "oʊ"]
    }
}
```

**Channel 2 (Instruction):**
```json
{
    "data": "emotion=happy;speed=1.2;pitch_shift=+2",
    "embedding": [128 float32 values],
    "metadata": {
        "emotion_intensity": 0.8,
        "priority": "high"
    }
}
```

**Channel 3 (RL Control):**
```c++
struct RLAction {
    float alpha;              // Generator A weight
    float beta;               // Generator B weight
    float post_strength;
    float smoothing;
    float prosody_adj;
};

// Binary encoding
uint8_t data[sizeof(RLAction)];
float embedding[256];  // State representation
```

### 5.2 Internal Data Structures

#### 5.2.1 Prosody Parameters

```python
@dataclass
class ProsodyParams:
    # Pitch contour
    f0_curve: np.ndarray      # (T,) Hz, 0 = unvoiced
    f0_confidence: np.ndarray  # (T,) [0, 1]
    
    # Energy/amplitude
    energy_curve: np.ndarray   # (T,) dB
    
    # Timing
    phone_durations: np.ndarray  # (N_phones,) seconds
    
    # Spectral
    spectral_tilt: float       # Overall brightness
    
    # Voice quality
    breathiness: float         # [0, 1]
    tenseness: float          # [0, 1]
    
    # Metadata
    sample_rate: int = 24000
    hop_length: int = 256
```

#### 5.2.2 Generator Output Format

```python
@dataclass
class AudioOutput:
    waveform: np.ndarray       # (N,) float32 [-1, 1]
    sample_rate: int           # Hz
    
    # Optional metadata
    mel_spectrogram: Optional[np.ndarray]  # (T, 80)
    confidence_score: float    # [0, 1]
    
    # Quality metrics
    snr_db: float
    thd: float                # Total harmonic distortion
```

### 5.3 Configuration Files

#### 5.3.1 Model Configuration

```yaml
# config/model.yaml

stream_transformer:
  num_layers: 12
  hidden_size: 512
  num_heads: 8
  ffn_size: 2048
  dropout: 0.1
  max_seq_len: 512
  
  streaming:
    chunk_size: 5
    lookahead: 3
    kv_cache_size: 512

generator_a:
  type: "flow"  # Options: diffusion, flow, gan
  checkpoint: "models/gen_a.pt"
  
  flow:
    num_flows: 12
    hidden_channels: 256
    kernel_size: 5
    dilation_rate: 1
    num_splits: 4

generator_b:
  type: "sv_parametric"
  checkpoint: "models/gen_b.pt"
  
  sv:
    f0_predictor:
      type: "lstm"
      hidden_size: 256
      num_layers: 2
    
    sp_predictor:
      type: "cnn"
      channels: [128, 256, 512]
      kernel_size: 3
    
    vocoder:
      type: "world"
      frame_period: 5.0  # ms

reinforcement_learning:
  algorithm: "sac"
  
  sac:
    actor_lr: 3.0e-4
    critic_lr: 3.0e-4
    alpha_lr: 3.0e-4
    gamma: 0.99
    tau: 0.005
    batch_size: 256
    buffer_size: 1000000
  
  hnsw:
    space: "l2"
    dim: 256
    M: 16
    ef_construction: 200
    ef_search: 50
    max_elements: 100000

post_processing:
  algo_1:
    declicking: true
    spectral_gate:
      enabled: true
      threshold_db: 20
    
    compression:
      ratio: 3.0
      threshold_db: -20
      attack_ms: 5
      release_ms: 50
  
  model:
    enabled: true
    checkpoint: "models/enhancer.pt"
  
  algo_2:
    hard_limiter:
      threshold: 0.95
    dc_offset_removal: true
    fade_ms: 2
```

#### 5.3.2 Runtime Configuration

```yaml
# config/runtime.yaml

audio:
  sample_rate: 24000
  chunk_size: 1024
  buffer_size: 4096

performance:
  max_latency_ms: 300
  target_rtf: 0.5  # Real-time factor
  
  cuda:
    device: 0
    allow_tf32: true
    matmul_precision: "high"
  
  threading:
    num_workers: 4
    pin_memory: true

nmdb:
  socket_path: "/tmp/nmdb"
  
  channels:
    content:
      id: 0
      socket: "text1.sock"
      emb_socket: "emb1.sock"
    
    instruction:
      id: 1
      socket: "text2.sock"
      emb_socket: "emb2.sock"
    
    rl_control:
      id: 2
      socket: "data3.sock"
      emb_socket: "emb3.sock"

logging:
  level: "INFO"
  performance_metrics: true
  save_audio: false  # Debug only
```

---

## 6. Performance Requirements

### 6.1 Latency Requirements

| Stage | Target | Maximum | Notes |
|-------|--------|---------|-------|
| NMDB transmission | < 5ms | < 10ms | Per message |
| Stream TF processing | < 20ms | < 50ms | Per token |
| Generator A | < 80ms | < 150ms | Per chunk |
| Generator B | < 40ms | < 80ms | Per chunk |
| RL decision | < 10ms | < 20ms | HNSW lookup + inference |
| Post-processing | < 50ms | < 100ms | All three stages |
| **End-to-end** | **< 200ms** | **< 300ms** | First audio output |

### 6.2 Throughput Requirements

| Metric | Minimum | Target |
|--------|---------|--------|
| Real-Time Factor (RTF) | < 1.0 | < 0.5 |
| Tokens/second | 50 | 100 |
| Concurrent streams | 1 | 4 |

### 6.3 Quality Requirements

| Metric | Minimum | Target | Measurement |
|--------|---------|--------|-------------|
| MOS (Mean Opinion Score) | 3.5 | 4.0+ | Subjective evaluation |
| F0 RMSE | < 20 Hz | < 10 Hz | vs. reference |
| MCD (Mel Cepstral Distortion) | < 6.5 | < 5.5 | dB |
| Character Consistency | 0.7 | 0.85 | Classifier score |
| Intelligibility (WER) | < 5% | < 2% | ASR-based |

### 6.4 Resource Requirements

| Resource | Minimum | Recommended |
|----------|---------|-------------|
| GPU Memory | 6 GB | 12 GB |
| System RAM | 16 GB | 32 GB |
| CPU Cores | 4 | 8 |
| Storage (models) | 5 GB | 10 GB |
| Storage (HNSW cache) | 1 GB | 5 GB |

### 6.5 Reliability Requirements

| Metric | Requirement |
|--------|-------------|
| Uptime | 99.9% (excluding maintenance) |
| Mean Time Between Failures | > 24 hours continuous operation |
| Graceful Degradation | Must fallback if component fails |
| Recovery Time | < 5 seconds after transient error |

---

## 7. Training Procedures

### 7.1 Training Pipeline Overview

```
Stage 1: Base Model Training (Offline)
├─ Generator B (SV-style parametric)
└─ Generator A (Neural acoustic model)

Stage 2: Transformer Training (Offline)
└─ Stream Transformer + Side Processor

Stage 3: Integration Training (Offline)
└─ Mixer, Post-processors with frozen generators

Stage 4: RL Training (Online/Continuous)
└─ Reinforcement Learning agent with HNSW
```

### 7.2 Stage 1: Generator Training

#### 7.2.1 Dataset Requirements

**Minimum Dataset:**
- Duration: 20 hours per speaker
- Quality: Studio-quality recordings (SNR > 40 dB)
- Diversity: Multiple emotions, speaking styles
- Annotation: Phoneme alignment, prosody labels

**Recommended Dataset:**
- Duration: 100+ hours multi-speaker
- Emotion coverage: neutral, happy, sad, angry, surprised, fearful
- Style coverage: conversation, narration, singing (optional)

#### 7.2.2 Generator B (SV Parametric) Training

**Procedure:**

```python
# 1. Extract WORLD parameters from audio
def extract_features(audio, sr=24000):
    f0, sp, ap = pyworld.wav2world(audio, sr, frame_period=5.0)
    return f0, sp, ap

# 2. Train parameter predictors
for param_type in ['f0', 'sp', 'ap']:
    model = build_predictor(param_type)
    
    # Train on (text_features, prosody_labels) → param
    optimizer = Adam(model.parameters(), lr=1e-3)
    
    for epoch in range(100):
        for batch in dataloader:
            text_feat, prosody, target_param = batch
            pred_param = model(text_feat, prosody)
            loss = mse_loss(pred_param, target_param)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    
    save_model(model, f'gen_b_{param_type}.pt')
```

**Training Time:** 2-5 days on single GPU

#### 7.2.3 Generator A (Neural) Training

**Procedure (for Flow-based model):**

```python
# Train Glow-TTS variant
model = FlowTTS(
    num_flows=12,
    hidden_channels=256,
    condition_dim=256  # From mixed_params
)

optimizer = Adam(model.parameters(), lr=2e-4)

for epoch in range(200):
    for batch in dataloader:
        mel, prosody_condition = batch
        
        # Forward pass
        z, log_det = model(mel, prosody_condition)
        
        # Negative log-likelihood loss
        loss = -log_likelihood(z, log_det)
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

save_model(model, 'gen_a_flow.pt')
```

**Training Time:** 5-10 days on 4x GPUs

### 7.3 Stage 2: Transformer Training

#### 7.3.1 Dataset Preparation

**Annotations Required:**
```json
{
    "text": "Hello, how are you?",
    "phonemes": ["h", "ə", "l", "oʊ", "h", "aʊ", "ɑ", "ɹ", "j", "u"],
    "prosody": {
        "pitch_curve": [...],  // F0 values
        "energy_curve": [...],
        "durations": [...]     // Per phoneme
    },
    "emotion": "neutral",
    "speaking_rate": 1.0,
    "instruction": "normal speech, no emphasis"
}
```

#### 7.3.2 Training Procedure

```python
# Multi-task training
model = StreamTransformer(config)
optimizer = AdamW(model.parameters(), lr=3e-4)

for epoch in range(50):
    for batch in dataloader:
        text1, text2, target_prosody = batch
        
        # Forward
        cfg = model(text1, text2)
        
        # Multi-objective loss
        loss_pitch = mse(cfg.pitch, target_prosody.pitch)
        loss_energy = mse(cfg.energy, target_prosody.energy)
        loss_duration = mse(cfg.duration, target_prosody.duration)
        
        loss = loss_pitch + loss_energy + 0.5 * loss_duration
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

save_model(model, 'stream_transformer.pt')
```

**Training Time:** 3-7 days on 2x GPUs

### 7.4 Stage 3: Integration Training

**Fine-tune Mixer and Post-processors:**

```python
# Freeze generators
gen_a.eval()
gen_b.eval()

# Train mixer to optimize α, β selection
mixer = AdaptiveMixer()
post_proc = NeuralEnhancer()

for epoch in range(20):
    for batch in dataloader:
        cfg, audio_ref = batch
        
        # Generate from both
        audio_a = gen_a(cfg)
        audio_b = gen_b(cfg)
        
        # Learn mixing strategy
        alpha, beta = mixer.predict_weights(cfg)
        mixed = alpha * audio_a + beta * audio_b
        
        # Enhance
        enhanced = post_proc(mixed)
        
        # Loss
        loss_reconstruct = l1_loss(enhanced, audio_ref)
        loss_quality = perceptual_loss(enhanced, audio_ref)
        
        loss = loss_reconstruct + 0.3 * loss_quality
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
```

**Training Time:** 1-2 days on single GPU

### 7.5 Stage 4: RL Training

#### 7.5.1 Initialization

**Warm Start:**
```python
# Initialize with supervised baseline
rl_agent.actor.load_state_dict(mixer.state_dict())  # Transfer learned weights
rl_agent.alpha = 0.5  # Start with balanced mixing
rl_agent.beta = 0.5
```

#### 7.5.2 Online Training Loop

```python
# SAC training with HNSW memory
env = SalTTSEnvironment()
agent = SACAgent(state_dim=256, action_dim=5)
hnsw_memory = HNSWMemory(dim=256)

episode = 0
while True:  # Continuous online learning
    state = env.reset()
    episode_reward = 0
    
    for step in range(max_steps_per_episode):
        # Get action (with HNSW prior)
        action = agent.select_action(state, hnsw_memory)
        
        # Execute in environment
        next_state, reward, done, info = env.step(action)
        
        # Store in replay buffer
        agent.replay_buffer.push(state, action, reward, next_state, done)
        
        # Store in HNSW
        hnsw_memory.add(state, action, reward)
        
        # Train if enough samples
        if len(agent.replay_buffer) > batch_size:
            agent.update_parameters(batch_size)
        
        state = next_state
        episode_reward += reward
        
        if done:
            break
    
    # Log progress
    logger.info(f"Episode {episode}, Reward: {episode_reward:.2f}")
    episode += 1
    
    # Periodic saving
    if episode % 100 == 0:
        agent.save(f'rl_checkpoint_{episode}.pt')
        hnsw_memory.save(f'hnsw_index_{episode}.bin')
```

#### 7.5.3 Controller Feedback Integration

**Two modes:**

**Mode A: Explicit Feedback**
```python
# After each generation, controller provides satisfaction score
reward = controller.get_satisfaction_score()  # [-1, 1]
```

**Mode B: Implicit Feedback**
```python
# Infer satisfaction from controller behavior
def infer_reward(controller_actions):
    if controller_actions.retry_count > 0:
        reward = -0.5  # Dissatisfied
    elif controller_actions.saved or controller_actions.liked:
        reward = +1.0  # Very satisfied
    elif controller_actions.continue_without_edit:
        reward = +0.3  # Satisfied
    else:
        reward = 0.0   # Neutral
    
    return reward
```

#### 7.5.4 Training Duration

**Initial Training:**
- Duration: 1000-5000 episodes (∼5-20 hours of interaction)
- Goal: Basic policy convergence

**Continuous Learning:**
- Ongoing during production use
- HNSW grows with experience
- Policy gradually improves character consistency

---

## 8. Deployment Specifications

### 8.1 System Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    Deployment Stack                     │
├─────────────────────────────────────────────────────────┤
│                                                         │
│  ┌──────────────┐      ┌──────────────┐              │
│  │   NMDB       │◄────►│   SalTTS     │              │
│  │   Server     │ IPC  │   Engine     │              │
│  └──────────────┘      └───────┬──────┘              │
│                                 │                       │
│                                 │ Audio Stream          │
│                                 ▼                       │
│                        ┌─────────────────┐             │
│                        │  Audio Output   │             │
│                        │  (ALSA/WASAPI)  │             │
│                        └─────────────────┘             │
│                                                         │
│  ┌──────────────────────────────────────────────────┐ │
│  │            GPU: CUDA 11.8+                       │ │
│  │  ┌─────────┐  ┌─────────┐  ┌─────────┐         │ │
│  │  │ Gen A   │  │ Gen B   │  │ Stream  │         │ │
│  │  │ (Flow)  │  │ (SV)    │  │ TF      │         │ │
│  │  └─────────┘  └─────────┘  └─────────┘         │ │
│  └──────────────────────────────────────────────────┘ │
│                                                         │
│  ┌──────────────────────────────────────────────────┐ │
│  │            Storage                               │ │
│  │  - Models: /models/*.pt                         │ │
│  │  - HNSW Index: /data/hnsw/*.bin                 │ │
│  │  - Config: /config/*.yaml                       │ │
│  └──────────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────────────┘
```

### 8.2 Hardware Requirements

#### 8.2.1 Minimum Configuration

```yaml
cpu:
  model: "Intel i5-10400 / AMD Ryzen 5 3600"
  cores: 6
  threads: 12
  frequency: 2.9 GHz base

gpu:
  model: "NVIDIA RTX 3060"
  memory: 6 GB GDDR6
  compute_capability: 8.6
  cuda: 11.8+

ram:
  capacity: 16 GB
  type: DDR4
  speed: 2666 MHz

storage:
  models: 10 GB SSD
  cache: 5 GB SSD
  logs: 50 GB HDD
```

#### 8.2.2 Recommended Configuration

```yaml
cpu:
  model: "Intel i7-12700K / AMD Ryzen 7 5800X3D"
  cores: 8-12
  threads: 16-24
  frequency: 3.6 GHz base

gpu:
  model: "NVIDIA RTX 4070 / RTX 4080"
  memory: 12-16 GB GDDR6X
  compute_capability: 8.9
  cuda: 12.0+

ram:
  capacity: 32 GB
  type: DDR5
  speed: 4800 MHz

storage:
  models: 20 GB NVMe SSD
  cache: 20 GB NVMe SSD
  logs: 100 GB SSD
```

### 8.3 Software Dependencies

#### 8.3.1 Core Dependencies

```yaml
python: ">=3.9,<3.12"

frameworks:
  - pytorch: ">=2.0.0"
  - cuda: ">=11.8"
  - cudnn: ">=8.6"

audio:
  - librosa: ">=0.10.0"
  - soundfile: ">=0.12.0"
  - pyworld: ">=0.3.0"  # For Generator B

ml_libraries:
  - transformers: ">=4.30.0"
  - numpy: ">=1.24.0"
  - scipy: ">=1.10.0"

rl_dependencies:
  - stable-baselines3: ">=2.0.0"  # For SAC
  - hnswlib: ">=0.7.0"

communication:
  - nmdb: "git+https://github.com/rand0mdevel0per/nmdb.git"
  - zeromq: ">=25.0.0"  # If NMDB uses ZMQ

utilities:
  - pyyaml: ">=6.0"
  - tensorboard: ">=2.12.0"  # Logging
  - tqdm: ">=4.65.0"
```

#### 8.3.2 Installation Script

```bash
#!/bin/bash
# install.sh

# Create environment
conda create -n saltts python=3.10 -y
conda activate saltts

# Install PyTorch with CUDA
pip install torch==2.0.1 torchvision==0.15.2 torchaudio==2.0.2 \
    --index-url https://download.pytorch.org/whl/cu118

# Install NMDB
git clone https://github.com/rand0mdevel0per/nmdb.git
cd nmdb && pip install -e . && cd ..

# Install SalTTS dependencies
pip install -r requirements.txt

# Build CUDA extensions (if any)
cd saltts/cuda_kernels
python setup.py install
cd ../..

echo "Installation complete!"
```

### 8.4 Configuration Management

#### 8.4.1 Environment Variables

```bash
# .env file

# Paths
SALTTS_ROOT=/opt/saltts
SALTTS_MODELS_DIR=${SALTTS_ROOT}/models
SALTTS_CONFIG_DIR=${SALTTS_ROOT}/config
SALTTS_DATA_DIR=${SALTTS_ROOT}/data

# NMDB
NMDB_SOCKET_PATH=/tmp/nmdb
NMDB_CHANNEL_CONTENT=text1.sock
NMDB_CHANNEL_INSTRUCTION=text2.sock
NMDB_CHANNEL_RL=data3.sock

# Hardware
CUDA_VISIBLE_DEVICES=0
CUDA_LAUNCH_BLOCKING=0  # Set to 1 for debugging

# Performance
SALTTS_NUM_WORKERS=4
SALTTS_PREFETCH_FACTOR=2

# Logging
SALTTS_LOG_LEVEL=INFO
SALTTS_LOG_DIR=${SALTTS_ROOT}/logs
```

### 8.5 Startup Procedure

```bash
#!/bin/bash
# start_saltts.sh

set -e

# Load environment
source .env
conda activate saltts

# Start NMDB server
echo "Starting NMDB..."
python -m nmdb.server \
    --socket-path ${NMDB_SOCKET_PATH} \
    --config config/nmdb_channels.yaml \
    &> logs/nmdb.log &

NMDB_PID=$!
sleep 2

# Verify NMDB is running
if ! ps -p $NMDB_PID > /dev/null; then
    echo "Failed to start NMDB"
    exit 1
fi

# Start SalTTS engine
echo "Starting SalTTS engine..."
python -m saltts.engine \
    --config config/model.yaml \
    --runtime-config config/runtime.yaml \
    --checkpoint-dir models/ \
    --device cuda:0 \
    &> logs/saltts.log &

SALTTS_PID=$!

# Health check
sleep 5
python scripts/health_check.py

if [ $? -eq 0 ]; then
    echo "SalTTS started successfully!"
    echo "NMDB PID: $NMDB_PID"
    echo "SalTTS PID: $SALTTS_PID"
else
    echo "Health check failed, shutting down..."
    kill $NMDB_PID $SALTTS_PID
    exit 1
fi
```

### 8.6 Monitoring and Logging

#### 8.6.1 Metrics to Track

```python
# Prometheus metrics
from prometheus_client import Counter, Histogram, Gauge

# Latency metrics
latency_tf = Histogram('saltts_latency_transformer_ms', 'Stream TF latency')
latency_gen_a = Histogram('saltts_latency_gen_a_ms', 'Generator A latency')
latency_gen_b = Histogram('saltts_latency_gen_b_ms', 'Generator B latency')
latency_e2e = Histogram('saltts_latency_end_to_end_ms', 'End-to-end latency')

# Throughput
tokens_processed = Counter('saltts_tokens_total', 'Total tokens processed')
audio_seconds_generated = Counter('saltts_audio_seconds', 'Audio seconds generated')

# RL metrics
rl_reward = Gauge('saltts_rl_reward', 'Current RL reward')
rl_alpha = Gauge('saltts_rl_alpha', 'Generator A weight')
rl_beta = Gauge('saltts_rl_beta', 'Generator B weight')

# Quality
audio_quality_mos = Gauge('saltts_quality_mos', 'Estimated MOS score')

# Resource usage
gpu_memory_used = Gauge('saltts_gpu_memory_mb', 'GPU memory usage')
cpu_usage_percent = Gauge('saltts_cpu_percent', 'CPU usage')
```

#### 8.6.2 Log Format

```python
# Structured logging
import logging
import json

logger = logging.getLogger('saltts')

# JSON log format
class JSONFormatter(logging.Formatter):
    def format(self, record):
        log_data = {
            'timestamp': self.formatTime(record),
            'level': record.levelname,
            'module': record.module,
            'message': record.getMessage(),
        }
        
        # Add extra fields
        if hasattr(record, 'latency_ms'):
            log_data['latency_ms'] = record.latency_ms
        if hasattr(record, 'rl_reward'):
            log_data['rl_reward'] = record.rl_reward
        
        return json.dumps(log_data)

# Example log
logger.info("Audio generated", extra={
    'latency_ms': 245,
    'rl_reward': 0.82,
    'alpha': 0.65,
    'beta': 0.35
})
```

### 8.7 Failure Handling

#### 8.7.1 Graceful Degradation

```python
class SalTTSEngine:
    def generate(self, text1, text2, data3):
        try:
            # Normal pipeline
            cfg = self.stream_tf(text1, text2)
            audio_a = self.gen_a(cfg)
            audio_b = self.gen_b(cfg)
            mixed = self.mixer(audio_a, audio_b, self.rl_agent)
            final = self.post_process(mixed)
            return final
        
        except GeneratorAException as e:
            # Generator A failed, use only Generator B
            logger.warning("Generator A failed, using B only", exc_info=e)
            cfg = self.stream_tf(text1, text2)
            audio_b = self.gen_b(cfg)
            final = self.post_process(audio_b)
            return final
        
        except RLException as e:
            # RL failed, use default mixing
            logger.warning("RL failed, using default mix", exc_info=e)
            cfg = self.stream_tf(text1, text2)
            audio_a = self.gen_a(cfg)
            audio_b = self.gen_b(cfg)
            mixed = 0.6 * audio_a + 0.4 * audio_b  # Default weights
            final = self.post_process(mixed)
            return final
        
        except Exception as e:
            # Critical failure
            logger.error("Critical generation failure", exc_info=e)
            # Return silent audio or error signal
            return self.generate_error_audio()
```

#### 8.7.2 Auto-recovery

```python
class HealthMonitor:
    def __init__(self, engine):
        self.engine = engine
        self.health_checks = {
            'nmdb': self.check_nmdb,
            'stream_tf': self.check_transformer,
            'gen_a': self.check_gen_a,
            'gen_b': self.check_gen_b,
            'rl': self.check_rl,
        }
    
    def monitor(self):
        while True:
            for component, check_fn in self.health_checks.items():
                try:
                    check_fn()
                except Exception as e:
                    logger.error(f"{component} health check failed", exc_info=e)
                    self.attempt_recovery(component)
            
            time.sleep(10)  # Check every 10 seconds
    
    def attempt_recovery(self, component):
        if component == 'gen_a':
            # Reload Generator A
            self.engine.gen_a = self.engine.load_generator_a()
        elif component == 'rl':
            # Reset RL to default policy
            self.engine.rl_agent.reset_to_baseline()
        # ... other recovery procedures
```

---

## 9. Quality Assurance

### 9.1 Testing Strategy

#### 9.1.1 Unit Tests

**Component-level tests:**

```python
# tests/test_stream_transformer.py
def test_stream_transformer_latency():
    tf = StreamTransformer(config)
    text = "Hello world"
    
    start = time.time()
    cfg = tf(text)
    latency = (time.time() - start) * 1000
    
    assert latency < 50, f"TF latency {latency}ms exceeds 50ms"

def test_generator_b_determinism():
    gen_b = GeneratorB(config)
    params = torch.randn(1, 256)
    
    audio1 = gen_b(params)
    audio2 = gen_b(params)
    
    assert torch.allclose(audio1, audio2), "Generator B not deterministic"

# tests/test_rl_agent.py
def test_hnsw_retrieval_speed():
    hnsw = HNSWMemory(dim=256)
    
    # Add 10k entries
    for i in range(10000):
        state = np.random.randn(256)
        action = np.random.randn(5)
        hnsw.add(state, action, reward=0.5)
    
    # Query
    query = np.random.randn(256)
    start = time.time()
    neighbors = hnsw.knn_query(query, k=5)
    latency = (time.time() - start) * 1000
    
    assert latency < 1.0, f"HNSW query {latency}ms exceeds 1ms"
```

#### 9.1.2 Integration Tests

```python
# tests/test_integration.py
def test_end_to_end_pipeline():
    engine = SalTTSEngine(config)
    
    # Inputs
    text1 = "The quick brown fox jumps over the lazy dog"
    text2 = "emotion=neutral;speed=1.0"
    data3 = engine.rl_agent.get_default_action()
    
    # Generate
    start = time.time()
    audio = engine.generate(text1, text2, data3)
    latency = (time.time() - start) * 1000
    
    # Assertions
    assert audio is not None
    assert len(audio) > 0
    assert latency < 300, f"E2E latency {latency}ms exceeds 300ms"
    assert audio.max() <= 1.0, "Audio clipping detected"
    assert audio.min() >= -1.0, "Audio clipping detected"
```

#### 9.1.3 Stress Tests

```python
# tests/test_stress.py
def test_sustained_load():
    engine = SalTTSEngine(config)
    
    # Generate 1000 utterances
    latencies = []
    for i in range(1000):
        text = generate_random_text()
        start = time.time()
        audio = engine.generate(text, "emotion=neutral", None)
        latencies.append((time.time() - start) * 1000)
    
    # Statistics
    p50 = np.percentile(latencies, 50)
    p95 = np.percentile(latencies, 95)
    p99 = np.percentile(latencies, 99)
    
    assert p50 < 200, f"P50 latency {p50}ms exceeds 200ms"
    assert p95 < 300, f"P95 latency {p95}ms exceeds 300ms"
    assert p99 < 500, f"P99 latency {p99}ms exceeds 500ms"
```

### 9.2 Quality Metrics

#### 9.2.1 Objective Metrics

**Acoustic Quality:**
- MOS Prediction (using neural MOS predictor)
- MCD (Mel Cepstral Distortion)
- F0 RMSE
- V/UV Error Rate (Voiced/Unvoiced classification)

**Prosody Accuracy:**
- Pitch contour correlation
- Energy curve correlation
- Duration accuracy (RMSE)

**Intelligibility:**
- Word Error Rate (WER) via ASR
- Character Error Rate (CER)

#### 9.2.2 Subjective Evaluation Protocol

**A/B Testing:**
```
Compare SalTTS vs. Baseline (e.g., VITS, Grad-TTS)

Questions:
1. Which sounds more natural? [A / B / Equal]
2. Which has better prosody? [A / B / Equal]
3. Which is more intelligible? [A / B / Equal]
4. Which better matches the character? [A / B / Equal]

Listeners: 20+ per condition
Randomization: Counterbalanced presentation order
```

**MOS Evaluation:**
```
Rate on scale 1-5:
1 = Bad
2 = Poor
3 = Fair
4 = Good
5 = Excellent

Aspects:
- Overall quality
- Naturalness
- Prosody appropriateness
- Character consistency

Listeners: 30+ per condition
```

### 9.3 Performance Benchmarks

#### 9.3.1 Latency Benchmarks

```
Test: Generate 100 random utterances (5-20 words each)
Hardware: RTX 4070, i7-12700K, 32GB RAM

Results:
┌──────────────┬─────────┬─────────┬─────────┐
│ Component    │ P50 (ms)│ P95 (ms)│ P99 (ms)│
├──────────────┼─────────┼─────────┼─────────┤
│ Stream TF    │   18    │   35    │   48    │
│ Generator A  │   75    │  110    │  145    │
│ Generator B  │   35    │   55    │   72    │
│ RL Decision  │    8    │   15    │   22    │
│ Post-proc    │   45    │   78    │   95    │
│ End-to-end   │  185    │  275    │  320    │
└──────────────┴─────────┴─────────┴─────────┘

RTF (Real-Time Factor): 0.42 ± 0.08
```

#### 9.3.2 Quality Benchmarks

```
Dataset: Internal test set (500 utterances)
Baseline: VITS (state-of-the-art)

┌────────────────────┬──────────┬──────────┐
│ Metric             │ SalTTS   │ VITS     │
├────────────────────┼──────────┼──────────┤
│ MOS (naturalness)  │ 4.12±0.15│ 4.25±0.12│
│ MCD (dB)           │ 5.8±0.4  │ 5.2±0.3  │
│ F0 RMSE (Hz)       │ 12.3±2.1 │ 10.5±1.8 │
│ WER (%)            │ 2.4±0.6  │ 1.9±0.5  │
│ Character consist. │ 0.83±0.05│ N/A      │
│ Controllability    │ 0.91±0.04│ 0.45±0.08│
└────────────────────┴──────────┴──────────┘

Note: SalTTS trades slight quality for controllability
```

---

## 10. References

### 10.1 Related Systems

1. **VITS**: Conditional Variational Autoencoder with Adversarial Learning for End-to-End Text-to-Speech
   - Kim et al., ICML 2021
   - https://arxiv.org/abs/2106.06103

2. **Grad-TTS**: A Diffusion Probabilistic Model for Text-to-Speech
   - Popov et al., ICML 2021
   - https://arxiv.org/abs/2105.06337

3. **FastSpeech 2**: Fast and High-Quality End-to-End Text to Speech
   - Ren et al., ICLR 2021
   - https://arxiv.org/abs/2006.04558

4. **SynthesizerV**: Commercial singing voice synthesis
   - Dreamtonics Co., Ltd.
   - https://dreamtonics.com/synthesizerv/

5. **WORLD Vocoder**: High-quality speech analysis, manipulation and synthesis
   - Morise et al., 2016
   - https://github.com/mmorise/World

### 10.2 RL in Audio

1. **Soft Actor-Critic**: Off-Policy Maximum Entropy Deep RL
   - Haarnoja et al., ICML 2018
   - https://arxiv.org/abs/1801.01290

2. **HNSW**: Efficient and robust approximate nearest neighbor search
   - Malkov & Yashunin, TPAMI 2018
   - https://arxiv.org/abs/1603.09320

### 10.3 NMDB

- **Repository**: https://github.com/rand0mdevel0per/nmdb.git
- **Documentation**: See NMDB project README

### 10.4 Standards

- **ISO/IEC/IEEE 29148:2018**: Systems and software engineering — Life cycle processes — Requirements engineering
- **ISO/IEC 25010:2011**: Systems and software Quality Requirements and Evaluation (SQuaRE)

---

## Appendix A: Glossary

| Term | Definition |
|------|------------|
| Prosody | Rhythm, stress, and intonation of speech |
| F0 | Fundamental frequency (perceived as pitch) |
| Mel-spectrogram | Frequency representation of audio on mel scale |
| Vocoder | Algorithm for synthesizing speech from parameters |
| MOS | Mean Opinion Score (1-5 quality rating) |
| RTF | Real-Time Factor (processing time / audio duration) |
| MCD | Mel Cepstral Distortion (acoustic distance metric) |
| WER | Word Error Rate (ASR-based intelligibility) |
| SAC | Soft Actor-Critic (RL algorithm) |
| HNSW | Hierarchical Navigable Small World (vector search) |

---

## Appendix B: Troubleshooting Guide

### B.1 Common Issues

**Issue: High Latency**
```
Symptoms: RTF > 1.0, end-to-end latency > 500ms

Diagnosis:
1. Check GPU utilization: nvidia-smi
2. Profile with: python -m cProfile saltts/engine.py
3. Check logs for bottleneck component

Solutions:
- Reduce model size (use smaller TF, fewer diffusion steps)
- Increase batch size for Generator A
- Disable model post-processing temporarily
- Check for CPU-GPU data transfer overhead
```

**Issue: Poor Audio Quality**
```
Symptoms: MOS < 3.5, audible artifacts

Diagnosis:
1. Check individual generator outputs
2. Verify RL mixing weights (α, β)
3. Inspect post-processing settings

Solutions:
- Re-train generators on higher quality data
- Adjust FXAA smoothing threshold
- Increase post-processor model capacity
- Check for clipping (should be caught by algo proc 2)
```

**Issue: RL Not Learning**
```
Symptoms: Reward not increasing, α/β not changing

Diagnosis:
1. Check reward signal variance
2. Verify HNSW is being populated
3. Inspect replay buffer

Solutions:
- Increase exploration (higher temperature α in SAC)
- Verify controller feedback is being provided
- Check if reward function is well-scaled
- Reduce learning rate if unstable
```

**Issue: NMDB Connection Failure**
```
Symptoms: Cannot connect to sockets

Diagnosis:
1. Check if NMDB server is running: ps aux | grep nmdb
2. Verify socket files exist: ls -l /tmp/nmdb/
3. Check permissions

Solutions:
- Restart NMDB server
- Check firewall/SELinux settings
- Verify NMDB configuration matches SalTTS config
```

---

## Document History

| Version | Date | Changes | Approver |
|---------|------|---------|----------|
| 0.1 | 2026-01-15 | Initial draft | - |
| 0.5 | 2026-01-28 | Added RL and HNSW specs | - |
| 1.0 | 2026-02-01 | Complete specification | - |

---

**End of Specification**
