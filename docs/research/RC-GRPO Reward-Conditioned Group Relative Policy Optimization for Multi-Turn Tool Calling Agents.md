# **RC-GRPO: Reward-Conditioned Group Relative Policy Optimization for Multi-Turn Tool Calling Agents**

**Haitian Zhong**[1 2 3] **Jixiu Zhai**[4 5] **Lei Song**[2] **Jiang Bian**[2] **Qiang Liu**[1] **Tieniu Tan**[1 6] 

## **Abstract**

Multi-turn tool calling is challenging for Large Language Models (LLMs) because rewards are sparse and exploration is expensive. A common recipe, SFT followed by GRPO, can stall when within-group reward variation is low (e.g., more rollouts in a group receive the all 0 or all 1 reward), making the group-normalized advantage uninformative and yielding vanishing updates. To address this problem, we propose **RC-GRPO** (RewardConditioned Group Relative Policy Optimization), which treats exploration as a controllable steering problem via discrete reward tokens. We first fine-tune a Reward-Conditioned Trajectory Policy (RCTP) on mixed-quality trajectories with reward goal special token (e.g., <|high ~~r~~ eward|>, <|low ~~r~~ eward|>) injected into the prompts, enabling the model to learn how to generate distinct quality trajectories on demand. Then during RL, we sample diverse reward tokens within each GRPO group and condition rollouts on the sampled token to improve within-group diversity, improving agvantage gains. On the Berkley Function Calling Leaderboard v4 (BFCLv4) multi-turn benchmark, our method yields consistantly improved performance than baselines, and the performance on Qwen-2.5-7B-Instruct even surpasses all closed-source API models. 

## **1. Introduction**

Tool-using Large Language Models (LLMs) can execute complex tasks by interleaving natural language reasoning with external API calls (Yao et al., 2023; Schick et al., 2023; 

> 1New Laboratory of Pattern Recognition (NLPR), State Key Laboratory of Multimodal Artificial Intelligence Systems (MAIS), Institute of Automation, Chinese Academy of Sciences 2Microsoft Research 3Zhongguancun Academy 4School of Mathematics and Statistics, Lanzhou University[5] Shanghai Innovation Institute[6] Nanjing University. Correspondence to: Lei Song _<_ lesong@microsoft.com _>_ . 

_Preprint. February 4, 2026._ 

Patil et al., 2023; Qin et al., 2024). However, for multi-turn tool calling, success is often measured by sparse, trajectorylevel rewards, making exploration costly. In this setting, group-relative policy-gradient methods such as Group Relative Policy Optimization (GRPO) are attractive because they avoid a critic, but their learning signal fundamentally depends on within-group variability: if the rewards within a sampled group have near-zero or even completely zero standard deviation, the group-normalized advantage becomes degenerate and policy updates vanish. 

A practical failure mode then appears in the standard SFTthen-GRPO pipeline. SFT on optimal demonstrations intentionally produces a peaked policy (a strong “golden-path” prior), which reduces rollout diversity and can substantially reduce within-group reward variance under GRPO. This “paradox of perfection” is especially severe for multi-turn tool calling with partial observability (Kaelbling et al., 1998; Sutton & Barto, 2018): a policy that is locally confident can repeatedly generate the same short-horizon behavior, leaving little informative contrast for group-relative advantages, consistent with recent analyses of vanishing updates when reward variability under the current policy is small (Razin et al., 2024). 

We propose **RC-GRPO** (Reward-Conditioned Group Relative Policy Optimization), which makes within-group diversity a controlled variable rather than a byproduct of sampling temperature. Inspired by return-conditioned generation (Chen et al., 2021; Schmidhuber, 2019), we first train a Reward-Conditioned Trajectory Policy (RCTP) on mixed-quality trajectories so that the policy can reliably produce distinct behaviors under different tokens; then, during RL with GRPO, we sample diverse reward tokens within each group and condition rollouts on the sampled token, explicitly injecting variance and systematically restoring non-degenerate group-relative advantages. 

Our principal contributions are summarized as follows. 

- We propose **RC-GRPO** . We first fine-tune a RewardConditioned Trajectory Policy (RCTP) on mixedquality trajectories by appending a reward-goal special token to the prompt, so the policy learns to generate systematically different-quality trajectories un- 

1 

**RC-GRPO: Reward-Conditioned Group Relative Policy Optimization for Multi-Turn Tool Calling Agents** 

**==> picture [482 x 267] intentionally omitted <==**

**----- Start of picture text -----**<br>
Golden Trajectories<br>SFT Objective Standard Rollout<br>SFT + GRPO 𝜏1, 𝑹𝟏 = 1<br>min<br>𝜃 [෍−log 𝜋][𝜃][(𝑎|𝒉)]<br>GRPO i fd = Rollouts Rollout Vanishing<br>= = “Oo 𝜏2, 𝑹𝟐 = 1 GRPO  advantage<br>at PeakedLess Variant   𝝅 C1) 𝒂𝒔 Rollout Update 𝑨 = 𝑹𝒋 −𝝁𝒈 = 𝟎<br>𝜏3, 𝑹𝟑 = 1 𝒋 𝝈<br>𝜽←𝜽 𝒈<br>Rollout +𝜶𝛁𝓙(𝜽)<br>: : Z 𝜏4, 𝑹𝟒 = 1<br>E 0.25<br>Rollout<br>𝜏5, 𝑹𝟓 = 1<br>Mixed Trajectories RCTP-FT Objective Reward Rollout<br>Conditioned<br>RC- 𝜏1, 𝑹𝟏 = 1<br>min GRPO<br>GRPO 𝜃 [෍−log 𝜋][𝜃][(𝑎|𝒉,][ 𝒓][)] Rollouts Rollout Robust<br>=] i “Oo 𝜏2, 𝑹𝟐 = 0 GRPO  Gradients<br>Conditioned on  <|low|> Bimodal  𝝅 𝒂𝒔 Conditioned on  <|high|> 𝜏3 Rollout , 𝑹𝟑 = 0 Update 𝑨𝒋 = 𝑹𝒋 𝝈−𝝁𝒈 > 𝝐<br>𝜽←𝜽 𝒈<br>Rollout +𝜶𝛁𝓙(𝜽)<br>. : 3 0.1 wv 𝜏4, 𝑹𝟒 = 1<br>Rollout<br>| . 4| ° NK E wy Action. Space 𝜏5, 𝑹𝟓 = 1<br>**----- End of picture text -----**<br>

_Figure 1._ Overview of RC-GRPO. **(Top)** Standard GRPO optimization from an SFT initialization can sharply reduce rollout diversity, yielding low within-group reward variance and a weak/vanishing advantage signal. **(Bottom)** Our RC-GRPO conditions rollouts on discrete reward tokens and samples diverse tokens within each group, explicitly injecting variance and producing informative advantages. 

- der different tokens. We then train the model with reward-conditioned GRPO (RC-GRPO), where each GRPO group samples diverse reward tokens and conditions rollouts on them, ensuring non-degenerate withingroup reward variation for group-normalized updates. 

- We conduct a series of experiments on Berkley Function Calling Leaderboard v4 multi-turn tool calling split using LLaMA-3.1-8B-Instruct and Qwen2.5-7BInstruct, and we report comparisons against standard SFT+GRPO baselines as well as several strong closed API models . 

- We analyze training dynamics to justify whether improvements are attributable to increased randomness (entropy trajectories and entropy–reward correlation) and to quantify within-group learning signal quality (advantage spread with KL/gradient statistics). We further provide a variance-based theoretical analysis. 

## **2. Related Work**

## **2.1. Tool-Calling LLMs and Benchmarks**

The capability of LLMs to use tools has been evaluated by benchmarks including the Berkeley Function Calling Leaderboard (BFCLv4) (Yan et al., 2024; Patil et al., 2023), API-Bank (Li et al., 2023), and ToolRL (Wang et al., 2024a). 

We focus on BFCLv4’s multi-turn subset, which requires agents to maintain state across sequential tool calls to solve complex queries. In contrast, many tool-use benchmarks (e.g., ToolBench (Xu et al., 2023)) primarily evaluate singleturn function selection or parameter correctness without requiring persistent state tracking. 

Toolformer (Schick et al., 2023) pioneered self-supervised tool learning, while ReAct (Yao et al., 2023) introduced interleaved reasoning and acting. ToolLLM (Qin et al., 2024) scaled tool-use training to large collections of realworld APIs. While prompt engineering and standard SFT have shown promise, they often struggle with error recovery and long-horizon reasoning. Recent work focuses on closedloop agents (Xi et al., 2023; Wang et al., 2024b), which is closely related to our setting. 

## **2.2. RL-based Policy Optimization for LLMs**

Proximal Policy Optimization (PPO) (Schulman et al., 2017) has been the standard RL algorithm for RLHF (Ouyang et al., 2022; Stiennon et al., 2020). However, PPO requires a separate value network (critic), which doubles the memory footprint. GRPO (DeepSeek-AI, 2025) removes the critic by estimating advantages relative to a group of outputs generated from the same prompt, reducing memory by _∼_ 50%. Direct Preference Optimization (DPO) (Rafailov 

2 

**RC-GRPO: Reward-Conditioned Group Relative Policy Optimization for Multi-Turn Tool Calling Agents** 

et al., 2023) similarly avoids explicit reward modeling but requires pairwise preferences. 

Recent work has highlighted unique challenges in _multiturn_ agent RL. RAGEN (Wang et al., 2025a) identifies the “Echo Trap” phenomenon where agents overfit to locally rewarded reasoning patterns, proposing trajectory-level rewards. SimpleTIR (Wang et al., 2025b) addresses training instability from tool feedback deviating from pretrained distributions by filtering void turns during GRPO. Agentic RL with Implicit Step Rewards (Putta et al., 2025) tackles sparse reward credit assignment via implicit process reward models. Agent Early Experience (Zhang et al., 2024) demonstrates that LLMs can perform model-based planning when fine-tuned to predict environment states. 

## **2.3. Return-Conditioned Learning**

Return-Conditioned Learning approaches, such as Decision Transformers (Chen et al., 2021) and Upside-Down RL (Schmidhuber, 2019), reframe reinforcement learning as a sequence modeling problem. Instead of estimating value functions or policy gradients, these methods learn a conditional policy _π_ ( _a|s, R_ ) where _R_ represents the target return. During inference, the model is conditioned on a high return value to generate optimal trajectories. This paradigm has been extended to offline RL settings by the Trajectory Transformer (Janner et al., 2021), which models the joint distribution of states, actions, and rewards. 

## **3. Method**

Our method is motivated by a practical pathology observed when applying group-based policy optimization to strong tool-using LLMs. Starting from a high-quality SFT policy, rollouts within a GRPO group can become nearly identical, reducing intra-group reward variance and weakening the relative-advantage signal. In Sec. 4.3 (Q4 in Sec. 4), we formalize this “gradient collapse” phenomenon and show how reward-conditioned rollout generation restores withingroup variance without requiring high policy entropy. 

In Sec. 3.1, we first formalize multi-turn tool calling as a POMDP and introduce our reward-conditioned policy parameterization. Sec. 3.2 then describes Stage 1, where we fine-tune a Reward-Conditioned Trajectory Policy (RCTP) on mixed trajectories labeled by discrete reward tokens. Sec. 3.3 presents Stage 2, where we optimize the policy using GRPO with reward-conditioned sampling to maintain within-group diversity. 

## **3.1. Preliminaries**

We formalize multi-turn tool calling as a Partially Observable Markov Decision Process (POMDP). The agent interacts with the environment until episode termination. At each 

turn _t ∈{_ 1 _, . . . , T_ max _}_ , the user provides a natural language query _ut_ , and the agent generates an action _at_ , a JSONformatted tool call containing name and args fields. The environment executes this call and returns an observation _ot_ . The episode terminates when the agent invokes a termination action (e.g., done()) or reaches the maximum turn limit. The history _ht_ = ( _u_ 0 _, a_ 0 _, o_ 0 _, . . . , ut−_ 1 _, at−_ 1 _, ot−_ 1 _, ut_ ) accumulates all prior context up to the current query. A complete interaction forms a trajectory _τ_ = ( _hT , aT , oT_ ). 

Following the return-conditioned paradigm of Decision Transformers, we model the policy as _πθ_ ( _at|ht, r_ ), where _r ∈R_ is a discrete reward token indicating expected trajectory quality. The token set _R_ contains two levels: <|high ~~r~~ eward|> and <|low ~~r~~ eward|>. This conditioning enables controllable generation: at inference, we set _r_ = <|high ~~r~~ eward|> to elicit optimal behavior; during training, we sample diverse _r_ values to inject variance into rollout groups. 

## **3.2. Stage 1: Reward-Conditioned Trajectory Policy (RCTP) Finetuning**

The first stage transforms the base LLM _π_ base into a RewardConditioned Trajectory Policy (RCTP) capable of generating trajectories _τ_ of varying quality based on the conditioning token _r_ . We construct the mixed-quality dataset _D_ = _{_ ( _τi, ri_ ) _}[N] i_ =1[by pairing each trajectory with its corre-] sponding reward token. In practice, _D_ is curated by combining expert (successful) trajectories from the benchmark ground truth with diverse failure trajectories generated by exploration rollouts, and then injecting the appropriate reward token into each example; see Appendix B for full details. (Yan et al., 2024) 

**Reward Token Quantization.** We compute _R_ ( _τi_ ) for each trajectory using Eq. 5 (defined in Sec. 3.3). Given the binary nature of our reward signal, we map the outcomes directly to the categorical token set _R_ = _{_ <|high ~~r~~ eward|> _,_ <|low ~~r~~ eward|> _}_ : 

**==> picture [234 x 41] intentionally omitted <==**

**Finetuning Objective.** We fine-tune _π_ base to learn the conditional distribution _πθ_ ( _at|ht, r_ ). The reward token _r_ is prepended to the history _ht_ before each assistant turn. The objective maximizes log-likelihood over _D_ : 

**==> picture [206 x 31] intentionally omitted <==**

After training, we obtain the reference policy _π_ ref _← πθ_ , which serves as both the initialization and KL anchor for 

3 

**RC-GRPO: Reward-Conditioned Group Relative Policy Optimization for Multi-Turn Tool Calling Agents** 

Stage 2. The model learns to correlate _r_ with action quality: conditioning on <|high ~~r~~ eward|> produces optimal actions _at_ , while <|low ~~r~~ eward|> generates plausible failures. 

## **3.3. Stage 2: Reward-Conditioned Group Relative Policy Optimization (RC-GRPO)**

In Stage 2, we start from the Stage 1 reference policy _π_ ref and optimize the trainable policy _πθ_ using GRPO with reward-conditioned sampling. For each prompt, GRPO draws a _group_ of _G_ trajectories; we obtain within-group diversity by sampling a discrete reward token _r ∈R_ for each trajectory from a fixed distribution _P_ sample( _r_ ) (defined in Eq. 3) and conditioning rollouts on that token. This injects structured variance into each group—a prerequisite for non-degenerate, group-normalized advantages—and is not reliably achieved by temperature/entropy tuning alone when _π_ ref is highly peaked. 

**Reward-Conditioned Rollout.** For each prompt _u_ 0, we generate a group of _G_ trajectories _{τ_ 1 _, . . . , τG}_ . Unlike standard GRPO which samples from an unconditional _πθ_ ( _a|h_ ), we first sample a reward token _rj ∼ P_ sample( _r_ ) for each member _j ∈{_ 1 _, . . . , G}_ : 

**==> picture [228 x 30] intentionally omitted <==**

Here, _p_ is a hyperparameter set to match the proportion of successful (expert) trajectories in the RCTP’s training dataset _D_ ; the setting of this parameter can be found in Appendix B.1.1. This ensures that the sampling prior aligns with the model’s learned distribution, preventing distribution shift while still guaranteeing variance injection. Then, for each turn _t_ in trajectory _τj_ , the policy generates: 

**==> picture [159 x 12] intentionally omitted <==**

This steers generation toward diverse quality modes: trajectories with _rj_ = <|high ~~r~~ eward|> tend toward optimal actions, while those with _rj_ = <|low ~~r~~ eward|> explore suboptimal paths—preventing variance collapse. 

**Trajectory-Level Reward Function.** To align with the unified evaluation framework of modern agentic benchmarks, we adopt a unified trajectory-level reward function _R_ ( _τ_ ) that evaluates the overall success of the interaction. This reward serves dual purposes: (1) constructing the reward tokens _r ∈R_ for building dataset _D_ in Stage 1, and (2) calculating advantages during GRPO in Stage 2. 

We formulate the reward as a composition of two essential factors: 

**==> picture [163 x 11] intentionally omitted <==**

**State/Goal Consistency (** _R_ **state).** Measures whether the agent drives the environment to a correct terminal condition. For BFCL, this compares the final environment state against the state obtained by replaying golden actions (e.g., exact match of file systems or databases). 

**Essential Action / Constraint Coverage (** _R_ **action).** Measures whether required actions and constraints are satisfied over the full interaction. For BFCL, we check that every essential tool call from the ground truth appears in the trajectory with correct parameters. 

In this framework, the reward acts as a binary success signal ( _R_ ( _τ_ ) _∈{_ 0 _,_ 1 _}_ ). A trajectory is considered successful ( _R_ = 1) only if it achieves the desired state _and_ satisfies all procedural constraints; otherwise, it is failure ( _R_ = 0). This binary signal maps directly to our token set: _R_ = 1 = _⇒_ <|high ~~r~~ eward|> and _R_ = 0 = _⇒_ <|low ~~r~~ eward|>. 

**Group-Relative Advantage.** We compute _R_ ( _τj_ ) for each trajectory using Eq. 5. Following GRPO (DeepSeek-AI, 2025), we normalize rewards within the group to obtain advantage _Aj_ . Because our group contains trajectories under different tokens _rj ∈R_ , the group statistics capture variance across quality modes: 

**==> picture [237 x 83] intentionally omitted <==**

Here _ϵ_ stab _>_ 0 is a small numerical stability constant. 

**Optimization Objective.** The RC-GRPO loss follows the PPO-style clipped objective used in GRPO (DeepSeek-AI, 2025), adapted to the conditioned policy _πθ_ ( _at|ht, r_ ). Let _πθ_ old denote the policy that generated the sampled group, and define the (trajectory-level) importance ratio 

**==> picture [182 x 30] intentionally omitted <==**

Then the loss is 

**==> picture [227 x 76] intentionally omitted <==**

4 

**RC-GRPO: Reward-Conditioned Group Relative Policy Optimization for Multi-Turn Tool Calling Agents** 

- **Algorithm 1** RC-GRPO Full Pipeline 1: **Require:** Policy _πθ_ , reference policy _π_ ref _← π_ base 2: **Require:** Dataset _D_ , training prompts _D_ train 3: **Require:** Hyperparameters: learning rate _η_ , KL coefficient _β_ , group size _G_ , sampling distribution _P_ sample( _r_ ) 

- 4: **Notation:** _τ_ = ( _a_ 1 _, . . . , aT_ ) trajectory; _ht_ history at step _t_ ; _ρj_ ( _θ_ ) = _πθ_ ( _τj_ ) _/π_ ref( _τj_ ) importance ratio 

- 5: // STAGE 1: REWARD-CONDITIONED TRAJECTORY POLICY (RCTP) FINETUNING 

- 6: Compute _R_ ( _τ_ ) for each trajectory _τ ∈D_ (state match _∧_ essential-action coverage; see Sec. 3.3 and App. D) _▷_ Eq. 5 

- 7: Assign a reward token _r_ ( _τ_ ) _∈ R_ via _r_ ( _τ_ ) = <|high ~~r~~ eward|> if _R_ ( _τ_ ) = 1, else <|low ~~r~~ eward|> _▷_ Sec. 3.2 _T_ 

- 8: Define _L_ RCTP = _−_ E( _τ,r_ ) _∼D_ �� _t_ =1[log] _[ π]_[ref][(] _[a][t][|][ h][t][, r]_[)] � 9: Update _π_ ref by minimizing _L_ RCTP 

- 10: // STAGE 2: REWARD-CONDITIONED GRPO (RCGRPO) 

- 11: Initialize _πθ ← π_ ref 

- 12: **repeat** 13: **for** each prompt _u_ 0 _∈D_ train **do** 14: **for** _j_ = 1 **to** _G_ **do** 15: Sample _rj ∼ P_ sample( _r_ ) and roll out _τj ∼ πθ_ ( _· | h, rj_ ) 

- 16: **end for** 17: Compute rewards _{R_ ( _τj_ ) _}[G] j_ =1 and groupnormalized advantages _{Aj}[G] j_ =1 

- 18: Update _θ ← θ − η ∇θL_ RC-GRPO( _θ_ ), where 19: _L_ RC-GRPO( _θ_ ) = _− G_[1] � _Gj_ =1[min] � _ρj_ ( _θ_ ) _Aj,_ clip( _ρj_ ( _θ_ ) _,_ 1 _− ϵ,_ 1 + _ϵ_ ) _Aj_ � + _β D_ KL( _πθ ∥ π_ ref). 

- 20: **end for** 21: **until** convergence 

**Compared Methods.** We compare five training configurations. The _Base Model_ is the original instruction-tuned LLM without any additional task-specific finetuning on BFCLv4. Our three baselines are: (i) supervised finetuning (SFT) followed by Group Relative Policy Optimization (GRPO), (ii) SFT followed by reward-conditioned GRPO (RC-GRPO), and (iii) reward-conditioned trajectory-policy finetuning (RCTP-FT) followed by standard GRPO. Our full method combines RCTP-FT initialization with RC-GRPO in the RL stage. 

**API Model Baselines.** In addition, we report BFCLv4 validation accuracy for several closed API models (Opus-4.5, Sonnet-4.5, GLM-4.7, Gemini-3-Pro, GPT-5.2) evaluated under the same API-calling setting. 

At inference, we condition on _r_ = <|high ~~r~~ eward|> for optimal performance. Hyperparameter configurations are provided in Appendix E. 

## **4.2. Main Results**

We first present the overall performance of RC-GRPO compared to the baselines. Table 1 reports accuracy on BFCLv4 (overall and by category). 

On **Qwen2.5-7B** , our full pipeline (RCTP-FT + RC-GRPO) achieves **85.00%** overall accuracy, improving upon all reported baselines: Base Model (11.25%), SFT + GRPO (48.75%), SFT + RC-GRPO (46.25%), and RCTP-FT + GRPO (73.75%). On **LLaMA-3.1-8B** , our method achieves **48.75%** overall accuracy, improving over SFT + GRPO (35.00%) and matching SFT + RC-GRPO (35.00%), and outperforming the Base Model (0.00%) and RCTP-FT + GRPO (46.25%). For reference, the best-performing closed API baseline in Table 1 achieves 61.25% overall accuracy, which remains below our best open-weights result (85.00% on Qwen2.5-7B). Full model/version details are summarized in Appendix C. 

## where

## **4.3. Analysis**

**==> picture [232 x 24] intentionally omitted <==**

Here _ϵ_ is the clipping range and _β_ is the KL coefficient. Over training, _πθ_ improves the expected _R_ ( _τ_ ) across sampled conditions while the clipping and KL regularization stabilize updates. 

## **4. Experiments**

## **4.1. Experimental Setup**

We evaluate our method on **Berkeley Function Calling Leaderboard (BFCLv4)** (Yan et al., 2024) using two base models: **LLaMA-3.1-8B-Instruct** (Dubey et al., 2024) and **Qwen2.5-7B-Instruct** (Yang et al., 2024). 

To better understand where RC-GRPO helps (and why), we break the analysis into four focused questions, covering the roles of reward conditioning, RCTP initialization, training dynamics, and a supporting theoretical explanation. 

**Q1: Does Reward Conditioning improve multi-turn tool calling ability compared to traditional GRPO?** To isolate the effect of Reward Conditioning (RC) during RL, we compare traditional GRPO vs. RC-GRPO while holding the initialization fixed to RCTP-FT in Table 2. 

The results show that, once the policy is initialized with RCTP-FT, adding RC during RL consistently improves performance: +2.50% on LLaMA-3.1-8B (46.25% _→_ 48.75%) and +11.25% on Qwen2.5-7B (73.75% _→_ 85.00%). 

5 

**RC-GRPO: Reward-Conditioned Group Relative Policy Optimization for Multi-Turn Tool Calling Agents** 

| **Model**<br>**Method/Version**<br>**Overall Acc.**                             | **Model**<br>**Method/Version**<br>**Overall Acc.** | **Base**<br>**Miss Func**<br>**Miss Param**<br>**Long Context**<br>11.11%<br>17.65%<br>4.54%<br>13.04%<br>55.56%<br>35.29%<br>50.00%<br>52.17%<br>50.00%<br>35.29%<br>50.00%<br>47.82%<br>66.67%<br>64.71%<br>77.27%<br>82.61% | **Base**<br>**Miss Func**<br>**Miss Param**<br>**Long Context**<br>11.11%<br>17.65%<br>4.54%<br>13.04%<br>55.56%<br>35.29%<br>50.00%<br>52.17%<br>50.00%<br>35.29%<br>50.00%<br>47.82%<br>66.67%<br>64.71%<br>77.27%<br>82.61% | **Base**<br>**Miss Func**<br>**Miss Param**<br>**Long Context**<br>11.11%<br>17.65%<br>4.54%<br>13.04%<br>55.56%<br>35.29%<br>50.00%<br>52.17%<br>50.00%<br>35.29%<br>50.00%<br>47.82%<br>66.67%<br>64.71%<br>77.27%<br>82.61% |
| ------------------------------------------------------------------------------- | --------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| **Qwen2.5-7B**<br>Base Model<br>SFT + GRPO<br>SFT + RC-GRPO<br>RCTP-FT + GRPO   | 11.25%<br>48.75%<br>46.25%<br>73.75%                | 11.11%<br>17.65%<br>55.56%<br>35.29%<br>50.00%<br>35.29%<br>66.67%<br>64.71%                                                                                                                                                   | 4.54%<br>50.00%<br>50.00%<br>77.27%                                                                                                                                                                                            |                                                                                                                                                                                                                                |
| RCTP-FT + RC-GRPO (Ours)                                                        | **85.00%**                                          | **77.78%**<br>**88.23%**                                                                                                                                                                                                       | **81.81%**                                                                                                                                                                                                                     | **91.30%**                                                                                                                                                                                                                     |
| **LLaMA-3.1-8B**<br>Base Model<br>SFT + GRPO<br>SFT + RC-GRPO<br>RCTP-FT + GRPO | 0.00%<br>35.00%<br>35.00%<br>46.25%                 | 0.00%<br>0.00%<br>38.89%<br>17.67%<br>44.44%<br>17.64%<br>33.33%<br>**35.29%**                                                                                                                                                 | 0.00%<br>40.91%<br>36.36%<br>54.55%                                                                                                                                                                                            | 0.00%<br>39.13%<br>39.13%<br>**56.52%**                                                                                                                                                                                        |
| RCTP-FT + RC-GRPO (Ours)                                                        | **48.75%**                                          | **38.89%**<br>**35.29%**                                                                                                                                                                                                       | **60.87%**                                                                                                                                                                                                                     | 54.54%                                                                                                                                                                                                                         |
| **Opus-4.5**<br>claude-opus-4-5-20251101                                        | 61.25%                                              | 55.56%<br>65.22%                                                                                                                                                                                                               | 64.71%                                                                                                                                                                                                                         | 59.09%<br>65.22%<br>65.22%<br>60.87%<br>65.22%                                                                                                                                                                                 |
| **GLM-4.7**<br>glm-4.7                                                          | 58.75%                                              | 55.56%<br>58.82%                                                                                                                                                                                                               | 54.55%                                                                                                                                                                                                                         |                                                                                                                                                                                                                                |
| **Sonnet-4.5**<br>claude-sonnet-4-5-20250929                                    | 57.50%                                              | 44.44%<br>58.82%                                                                                                                                                                                                               | 59.09%                                                                                                                                                                                                                         |                                                                                                                                                                                                                                |
| **Gemini-3-Pro**<br>gemini-3-pro-preview                                        | 53.75%                                              | 55.56%<br>64.71%                                                                                                                                                                                                               | 36.36%                                                                                                                                                                                                                         |                                                                                                                                                                                                                                |
| **GPT-5.2**<br>gpt-5.2-2025-12-11                                               | 50.00%                                              | 38.89%<br>47.06%                                                                                                                                                                                                               | 45.45%                                                                                                                                                                                                                         |                                                                                                                                                                                                                                |

_Table 1._ Performance comparison on the BFCLv4 validation split (overall and by category). 

_Table 2._ Ablation: Effect of Reward Conditioning (RC) under RCTP-FT initialization. 

| **Setting**        | **w/o RC** | **w/ RC** | ∆       |
| ------------------ | ---------- | --------- | ------- |
| **_LLaMA-3.1-8B_** |            |           |         |
| RCTP-FT init       | 46.25%     | 48.75%    | +2.50%  |
| **_Qwen2.5-7B_**   |            |           |         |
| RCTP-FT init       | 73.75%     | 85.00%    | +11.25% |

## **Q2: Is the RCTP initialization necessary?**

Table 3 summarizes two complementary observations: (i) starting from an SFT initialization, adding reward conditioning during RL has little impact, and (ii) under RC-GRPO, switching the initialization from traditional FT to RCTP-FT yields a large gain. 

_Table 3._ RCTP-FT is necessary: (A) from an SFT init, adding RC during RL has little impact; (B) under RC-GRPO, switching to RCTP-FT yields large gains. 

| **(A) Add RC during RL (SFT init)** | **(A) Add RC during RL (SFT init)** |                |         |
| ----------------------------------- | ----------------------------------- | -------------- | ------- |
| **Model**                           | **w/o RC**                          | **w/ RC**      | ∆       |
| LLaMA-3.1-8B                        | 35.00%                              | 35.00%         | +0.00%  |
| Qwen2.5-7B                          | 48.75%                              | 46.25%         | -2.50%  |
| **(B) Switch init**                 | **under RC-GRPO**                   |                |         |
| **Model**                           | **w/o RCTP-FT**                     | **w/ RCTP-FT** | ∆       |
| LLaMA-3.1-8B                        | 35.00%                              | 48.75%         | +13.75% |
| Qwen2.5-7B                          | 46.25%                              | 85.00%         | +38.75% |

Table 3(A) shows that adding RC during RL from an SFT initialization yields negligible gains, likely because SFT does not expose the policy to mixed-quality, rewardconditioned trajectories, which highlights the necessity 

of RCTP-FT. In contrast, Table 3(B) shows that switching the initialization from SFT to RCTP-FT under RCGRPO yields large improvements: +13.75% on LLaMA3.1-8B (35.00% _→_ 48.75%) and +38.75% on Qwen2.5-7B (46.25% _→_ 85.00%). 

## **Q3: Does reward conditioning improve GRPO by stabilizing the update signal (non-vanishing KL/advantage spread), rather than by increasing randomness?**

A natural concern is that reward conditioning might act like a proxy for higher sampling temperature (or an entropy bonus), i.e., improving exploration primarily by increasing randomness. To test this hypothesis, we analyze training logs from four Qwen2.5-7B BFCLv4 runs and examine (i) the entropy trajectory and (ii) the correlation between entropy and training reward within each run. Here, _ρ_ denotes the Pearson correlation coefficient computed across training steps between the logged entropy values and the logged training reward values (no smoothing). We compute early/late summaries using 70-step windows, since 70 is approximately the last one-fifth of the total training horizon in these runs. 

Taken together, Table 4 and Fig. 2 show that higher entropy is not required to maintain within-group diversity under RC-GRPO. In our best-performing setting (RCTP+RC), entropy decreases over training (0.079 _→_ 0.037), yet reward improves and the entropy–reward correlation is negative ( _ρ_ = _−_ 0 _._ 15). Meanwhile, under standard GRPO from the same RCTP initialization (RCTP+GRPO), reward is strongly positively correlated with entropy ( _ρ_ = +0 _._ 49), suggesting that entropy-based knobs act as an indirect and brittle route to exploration when the policy becomes peaked. 

6 

**RC-GRPO: Reward-Conditioned Group Relative Policy Optimization for Multi-Turn Tool Calling Agents** 

**==> picture [487 x 207] intentionally omitted <==**

**----- Start of picture text -----**<br>
Advantage Spread Training Reward<br>RCTP-FT + RC-GRPO SFT + GRPO<br>4.00 0.9 4.00 0.9<br>3.75 0.8 3.75 0.8<br>0.7 0.7<br>3.50 3.50<br>0.6 0.6<br>3.25 3.25<br>0.5 0.5<br>3.00 3.00<br>0.4 0.4<br>2.75 2.75<br>0.3 0.3<br>2.50 2.50<br>0.2 0.2<br>2.25 Adv. Spread: 3.58 0.1 2.25 Adv. Spread: 3.19 0.1<br>Reward: 0.76 Reward: 0.39<br>2.00 0.0 2.00 0.0<br>0 50 100 150 200 250 300 350 0 50 100 150 200 250 300 350<br>Training Step Training Step<br>Training Reward Training Reward<br>Advantage Spread (max - min) Advantage Spread (max - min)<br>**----- End of picture text -----**<br>

_Figure 2._ Training dynamics for Qwen2.5-7B on BFCLv4. We plot a proxy for within-group diversity (the gap between the maximum and minimum advantage within each sampled group) together with the training reward over time. 

_Table 4._ Entropy trajectory and entropy–reward correlation. RCGRPO achieves improvements with _decreasing_ entropy and a negative entropy–reward correlation, suggesting its benefit is not explained by higher randomness. 

| **Method**     | **Entropy**   | ∆       | _ρ_**(entropy, reward)** |
| -------------- | ------------- | ------- | ------------------------ |
| RCTP+RC (Ours) | 0.079_→_0.037 | _↓_54%  | _−_0_._15**              |
| RCTP+GRPO      | 0.029_→_0.066 | _↑_127% | +0_._49***               |
| SFT+GRPO       | 0.037_→_0.216 | _↑_489% | +0_._06(n.s.)            |
| SFT+RC         | 0.104_→_0.317 | _↑_205% | +0_._09(n.s.)            |

Early and late averages use 70-step windows (roughly one-fifth of training): Early = steps 1–70, Late = steps 280–350. ***: _p <_ 0 _._ 001, **: _p <_ 0 _._ 01, n.s.: not significant. 

## **Q4: Can we conduct theoretical justifications to explain why RC-GRPO works?**

So far, we have focused on empirical results. We now complement them with a simple theoretical analysis and connect it to the observed training dynamics, to better illustrate why RC-GRPO is stable. Specifically, we first analyze when standard GRPO can suffer from weak/vanishing group-normalized advantages, and then explain how rewardconditioned sampling restores within-group reward variance. 

We do not claim a complete theory of multi-turn agent training dynamics; rather, we propose a minimal variancebased explanation for a common failure mode of standard GRPO when initialized from a peaked policy (e.g., after strong SFT). The key observation is that the Stage 2 GRPO update is mediated by the group-normalized advantage _Aj_ = ( _R_ ( _τj_ ) _− µg_ ) _/_ ( _σg_ + _ϵ_ stab). When group rollouts receive identical rewards, we have _R_ ( _τj_ ) = _µg_ for all _j_ , so the numerator ( _R_ ( _τj_ ) _− µg_ ) is exactly zero and 

therefore _Aj_ = 0 (regardless of _σg_ and _ϵ_ stab). In this case, the advantage-weighted update vanishes and learning stalls. More generally, when rewards within a group are nearly identical, both ( _R_ ( _τj_ ) _− µg_ ) and _σg_ become small, yielding near-zero and/or noisy advantages (often effectively limited by the stability term _ϵ_ stab), which again weakens the learning signal. Proposition 4.2 formalizes one sufficient condition under which such collapse can arise for standard (unconditioned) GRPO on peaked policies, while Proposition 4.3 shows how reward-conditioned sampling can prevent it by injecting between-mode reward variability within each group. 

**Definition 4.1** (GRPO Advantage Collapse) **.** In GRPO with group size _G_ , the advantage for trajectory _τj_ is: 

**==> picture [156 x 25] intentionally omitted <==**

where _µg_ and _σg_ are the within-group mean and standard deviation of _R_ ( _τ_ ). The advantage _collapses_ when _σg →_ 0, causing _Aj →_ 0 for all _j_ regardless of actual rewards. 

**Proposition 4.2** (Vanishing Gradient in Peaked Policies) **.** _Let πref be trained on optimal demonstrations. Suppose that for each step t (and history ht on the optimal trajectory), the SFT objective achieves a small per-step cross-entropy/KL to the optimal Dirac policy π[∗]_ ( _·|ht_ ) _:_ 

**==> picture [184 x 12] intentionally omitted <==**

_Then for a group of G independent trajectories {τ_ 1 _, . . . , τG} sampled from πref, the probability that all trajectories match the optimal trajectory τ[∗] satisfies_ 

**==> picture [236 x 23] intentionally omitted <==**

7 

**RC-GRPO: Reward-Conditioned Group Relative Policy Optimization for Multi-Turn Tool Calling Agents** 

_On the event {τ_ 1 = _· · ·_ = _τG_ = _τ[∗] }, the within-group rewards are identical, so σg_ = 0 _and Aj_ = 0 _for all j. More generally, when πref is sufficiently peaked so that rollouts within a group induce nearly identical rewards, we have σg ≪ ϵstab and the normalized advantages are dominated by ϵstab, making the effective learning signal negligible._ 

_Proof Sketch._ Standard SFT on optimal-only data _D_ opt minimizes the negative log-likelihood of the optimal action, which can be written as _D_ KL( _π[∗] ∥π_ ref) when _π[∗]_ is a Dirac measure on the optimal action. If _D_ KL( _π[∗]_ ( _·|ht_ ) _∥ π_ ref( _·|ht_ )) _≤ ϵ_ sft, then _−_ log _π_ ref( _a[∗] t[|][h][t]_[)] _[≤] ϵ_ sft, hence _π_ ref( _a[∗] t[|][h][t]_[)] _[≥][e][−][ϵ]_[sft] _[≥]_[1] _[ −][ϵ]_[sft][.][Over] _[T]_[steps,] _P_ ( _τ_ = _τ[∗]_ ) _≥ e[−][T ϵ]_[sft] _≥_ 1 _− Tϵ_ sft, and for _G_ independent samples, _P_ ( _τ_ 1 = _· · ·_ = _τG_ = _τ[∗]_ ) _≥ e[−][GT ϵ]_[sft] _≥_ 1 _− GTϵ_ sft. When trajectories are identical, _R_ ( _τ_ 1) = _· · ·_ = _R_ ( _τG_ ) so _σg_ = 0 and all advantages collapse (hence the advantageweighted policy-gradient term is zero). See Appendix A for the full proof. 

The key insight of RC-GRPO is to _inject variance through conditioning_ via the reward token _r ∈R_ : 

**Proposition 4.3** (Variance Guarantee via Reward Conditioning) **.** _In RC-GRPO, each trajectory τj is conditioned on token rj ∼ Psample_ ( _r_ ) _. If πref learns distinct modes such that |_ E[ _R_ ( _τ_ ) _|ri_ ] _−_ E[ _R_ ( _τ_ ) _|rj_ ] _| ≥ ϵ for ri_ = _rj, then the within-group variance is lower-bounded:_ 

**==> picture [146 x 14] intentionally omitted <==**

_where σg_[2][=] _G_[1] � _Gj_ =1[(] _[R]_[(] _[τ][j]_[)] _[ −][µ][g]_[)][2] _[ is the (biased) within-] group second central moment and κ >_ 0 _depends on Psample_ ( _r_ ) _and G. In particular, with p defined as in Eq. 3, one may take κ_ = _[G] G[−]_[1] _[p]_[(1] _[ −][p]_[)] _[.]_ 

_Proof Sketch._ By the law of total variance, Var( _R_ ( _τ_ )) _≥_ Var _r_ (E[ _R_ ( _τ_ ) _|r_ ]). If the conditional means are separated by at least _ϵ_ , then Var( _R_ ( _τ_ )) _≥ p_ (1 _− p_ ) _ϵ_[2] . Since _σg_[2][is][the] group second central moment over _G_ i.i.d. draws, E[ _σg_[2][] =] _GG−_ 1[Var][(] _[R]_[(] _[τ]_[))] _[≥] GG−_ 1 _[p]_[(1] _[ −][p]_[)] _[ϵ]_[2][.][See][Appendix][A][for] details. 

_Remark_ 4.4 (Convergence Implication) _._ The expected variance lower bound E[ _σg_[2][]] _[ ≥][κϵ]_[2][has direct implications for] convergence speed. The signal-to-noise ratio of the GRPO gradient estimator depends on the typical scale of _σg_ ; by enforcing between-mode variability through _r_ and thereby preventing collapse of _σg_ in expectation, RC-GRPO maintains informative group-relative advantages throughout training. This contrasts with standard GRPO on peaked SFT models, where groups concentrate on a single trajectory and _σg_ collapses. 

In combination, Proposition 4.2 and Proposition 4.3 explain why RC-GRPO avoids within-group variance collapse in 

_Table 5._ Late-phase training dynamics (last 70 training steps). RCGRPO maintains high within-group diversity while keeping policy entropy low, consistent with the variance-guarantee mechanism. 

|     | **Method**     | **Spread** | **KL** | _∥g∥_ | _H_       |
| --- | -------------- | ---------- | ------ | ----- | --------- |
|     | RCTP+RC (Ours) | **3.58**   | 0.0010 | 2.7   | **0.037** |
|     | RCTP+GRPO      | 3.46       | 0.0004 | 2.5   | 0.066     |
|     | SFT+GRPO       | 3.22       | 0.0040 | 6.5   | 0.216     |
|     | SFT+RC         | 3.51       | 0.0033 | 14.2  | 0.317     |

Spread: max–min advantage within a sampled group; _∥g∥_ : gradient norm; _H_ : entropy. 

practice. To empirically validate these theoretical claims, we analyze training dynamics in the late phase (the last 70 training steps) across four Qwen2.5-7B runs. Guided by Proposition 4.2 and Proposition 4.3, we operationalize withingroup diversity using the _advantage spread_ —the difference between the maximum and minimum group-normalized advantage within each sampled group—as a direct proxy for how much signal the group normalization provides. 

Table 5 supports the variance-guarantee interpretation. Our method achieves the largest advantage spread (3.58) while maintaining the lowest entropy (0.037), indicating that within-group diversity is preserved without relying on increased policy randomness. In contrast, SFT + GRPO exhibits substantially higher entropy yet lower advantage spread, suggesting that entropy-based exploration alone is insufficient to reliably restore the within-group variability needed for informative group-normalized advantages. Across all runs, gradient norms remain non-zero, but the combination of high spread and low entropy in RC-GRPO is most consistent with the intended between-mode separation induced by reward conditioning. 

## **5. Conclusion**

We introduced RC-GRPO, a two-stage pipeline (RCTP finetuning + reward-conditioned GRPO) for multi-turn tool calling that mitigates variance collapse in group-normalized policy optimization by making within-group diversity a controlled variable. Empirically, RC-GRPO delivers consistent gains on BFCLv4 for both Qwen2.5-7B and LLaMA-3.18B, with particularly large improvements when combined with the RCTP initialization. Our analysis suggests these gains are explained by more informative group-relative advantages (and non-vanishing updates) rather than simply increasing policy randomness. Theoretically, we provide a variance-based perspective that clarifies when standard GRPO can degenerate under peaked SFT policies and why reward-conditioned sampling prevents collapse. We hope this framing helps bridge controllable generation and groupbased RL for training more reliable multi-turn tool-using agents. 

8 

**RC-GRPO: Reward-Conditioned Group Relative Policy Optimization for Multi-Turn Tool Calling Agents** 

## **Impact Statement**

This paper presents work whose goal is to advance the field of machine learning by improving the stability of reinforcement-learning optimization for multi-turn toolcalling agents. More reliable tool use can support beneficial applications such as automating routine digital tasks and enabling more capable assistants; at the same time, like other tool-using LLM systems, such capabilities may have dual-use implications if deployed without appropriate operational safeguards (e.g., access controls and monitoring). We expect the primary societal consequence of this work to be enabling further research on robust agent training and evaluation, rather than introducing fundamentally new deployment risks beyond those already associated with tool-enabled language models. 

## **References**

- Chen, L., Lu, K., Rajeswaran, A., Lee, K., Grover, A., Laskin, M., Abbeel, P., Srinivas, A., and Mordatch, I. Decision transformer: Reinforcement learning via sequence modeling. In _Advances in Neural Information Processing Systems_ , volume 34, pp. 15084–15097, 2021. 

- DeepSeek-AI. DeepSeek-R1: Incentivizing reasoning capability in LLMs via reinforcement learning. _arXiv preprint arXiv:2501.12948_ , 2025. 

- Dubey, A., Jauhri, A., Pandey, A., Kadian, A., Al-Dahle, A., Letman, A., Mathur, A., Schelten, A., Yang, A., Fan, A., et al. The Llama 3 herd of models. _arXiv preprint arXiv:2407.21783_ , 2024. 

- Janner, M., Li, Q., and Levine, S. Offline reinforcement learning as one big sequence modeling problem. _Advances in Neural Information Processing Systems_ , 34: 1273–1286, 2021. 

- Kaelbling, L. P., Littman, M. L., and Cassandra, A. R. Planning and acting in partially observable stochastic domains. _Artificial Intelligence_ , 101(1-2):99–134, 1998. 

- Li, M., Song, F., Yu, B., Yu, H., Li, Z., Huang, F., and Li, Y. API-Bank: A comprehensive benchmark for toolaugmented LLMs. _Conference on Empirical Methods in Natural Language Processing_ , 2023. 

- Ouyang, L., Wu, J., Jiang, X., Almeida, D., Wainwright, C., Mishkin, P., Zhang, C., Agarwal, S., Slama, K., Ray, A., et al. Training language models to follow instructions with human feedback. _Advances in Neural Information Processing Systems_ , 35:27730–27744, 2022. 

- Patil, S. G., Zhang, T., Wang, X., and Gonzalez, J. E. Gorilla: Large language model connected with massive APIs. _arXiv preprint arXiv:2305.15334_ , 2023. 

- Putta, P., Gur, I., Mills, E., Nova, A., Yu, A. F., and Gur, I. Agentic reinforcement learning with implicit step rewards. _arXiv preprint arXiv:2505.00119_ , 2025. 

- Qin, Y., Liang, S., Ye, Y., Zhu, K., Yan, L., Lu, Y., Lin, Y., Cong, X., Tang, X., Qian, B., et al. ToolLLM: Facilitating large language models to master 16000+ real-world APIs. _International Conference on Learning Representations_ , 2024. 

- Rafailov, R., Sharma, A., Mitchell, E., Ermon, S., Manning, C. D., and Finn, C. Direct preference optimization: Your language model is secretly a reward model. _Advances in Neural Information Processing Systems_ , 36, 2023. 

- Razin, N., Zhou, H., Nakkilan, P., Susskind, J., Saremi, O., Bradley, A., Thilak, V., and Littwin, E. Vanishing gradients in reinforcement finetuning of language models. In _International Conference on Learning Representations_ , 2024. arXiv:2310.20703. 

- Schick, T., Dwivedi-Yu, J., Dess`ı, R., Raileanu, R., Lomeli, M., Zettlemoyer, L., Cancedda, N., and Scialom, T. Toolformer: Language models can teach themselves to use tools. _Advances in Neural Information Processing Systems_ , 36, 2023. 

- Schmidhuber, J. Reinforcement learning upside down: Don’t predict rewards – just map them to actions. _arXiv preprint arXiv:1912.02875_ , 2019. 

- Schulman, J., Wolski, F., Dhariwal, P., Radford, A., and Klimov, O. Proximal policy optimization algorithms. _arXiv preprint arXiv:1707.06347_ , 2017. 

- Stiennon, N., Ouyang, L., Wu, J., Ziegler, D., Lowe, R., Voss, C., Radford, A., Amodei, D., and Christiano, P. F. Learning to summarize with human feedback. _Advances in Neural Information Processing Systems_ , 33: 3008–3021, 2020. 

- Sutton, R. S. and Barto, A. G. _Reinforcement Learning: An Introduction_ . MIT Press, 2nd edition, 2018. 

- Wang, C., Liu, Z., Xie, P., Wang, Z., Li, Y., and Xiong, C. ToolRL: Reward is all tool learning needs. _arXiv preprint arXiv:2404.07395_ , 2024a. 

- Wang, L., Xu, Z., Han, C., Shi, W., Zettlemoyer, L., Yih, W.-t., Yu, D., and Sil, A. RAGEN: Understanding selfevolution in LLM agents via multi-turn reinforcement learning. _arXiv preprint arXiv:2504.20073_ , 2025a. 

- Wang, X., Chen, Y., Yuan, L., Zhang, Y., Li, Y., Peng, H., and Ji, H. Executable code actions elicit better LLM agents. _International Conference on Machine Learning_ , 2024b. 

9 

**RC-GRPO: Reward-Conditioned Group Relative Policy Optimization for Multi-Turn Tool Calling Agents** 

- Wang, Z., Liu, P., Dou, Z., and Wen, J.-R. SimpleTIR: End-to-end reinforcement learning for multi-turn toolintegrated reasoning. _arXiv preprint arXiv:2504.13218_ , 2025b. 

- Xi, Z., Chen, W., Guo, X., He, W., Ding, Y., Hong, B., Zhang, M., Wang, J., Jin, S., Zhou, E., et al. The rise and potential of large language model based agents: A survey. _arXiv preprint arXiv:2309.07864_ , 2023. 

- Xu, Q., Hong, F., Li, B., Hu, C., Chen, Z., and Zhang, J. On the tool manipulation capability of open-source large language models. _arXiv preprint arXiv:2305.16504_ , 2023. 

- Yan, F., Mao, H., Ji, C. C.-J., Wang, T., Patil, S. G., Stoica, I., and Gonzalez, J. E. Berkeley Function Calling Leaderboard. https://gorilla.cs.berkeley. edu/leaderboard.html, 2024. 

- Yang, A., Yang, B., Hui, B., Zheng, B., Yu, B., Zhou, C., Li, C., Li, C., Liu, D., Huang, F., et al. Qwen2 technical report. _arXiv preprint arXiv:2407.10671_ , 2024. 

- Yao, S., Zhao, J., Yu, D., Du, N., Shafran, I., Narasimhan, K., and Cao, Y. ReAct: Synergizing reasoning and acting in language models. _International Conference on Learning Representations_ , 2023. 

- Zhang, S., Chen, Y., Liu, Q., Fu, Z., Qi, Z., Zhou, Y., Shao, J., and Yan, J. Agent learning via early experience. _arXiv preprint arXiv:2402.00088_ , 2024. Meta AI. 

10 

**RC-GRPO: Reward-Conditioned Group Relative Policy Optimization for Multi-Turn Tool Calling Agents** 

## **A. Theoretical Proofs**

This appendix provides formal proofs for the theoretical results presented in the main text. 

## **A.1. Proof of Proposition 4.2**

We first state the definitions and lemmas used in the proof. 

**Definition A.1** (Probability Space) **.** Let ( _A,_ Σ _, P_ ) be a discrete probability space over the set of actions _A_ . Let _π_ ref and _π[∗]_ be probability measures on this space. 

**Lemma A.2** (KL-Probability Bound) **.** _Let π[∗] be a Dirac measure concentrated at a[∗] , i.e., π[∗]_ ( _a[∗]_ ) = 1 _. If DKL_ ( _π[∗] ∥π_ ) _≤ ϵ, then:_ 

**==> picture [288 x 11] intentionally omitted <==**

_Proof of Lemma A.2._ Since _π[∗]_ is a Dirac measure: 

**==> picture [380 x 27] intentionally omitted <==**

Given _D_ KL( _π[∗] ∥π_ ) _≤ ϵ_ , we have _−_ log _π_ ( _a[∗]_ ) _≤ ϵ_ = _⇒ π_ ( _a[∗]_ ) _≥ e[−][ϵ]_ . Using the inequality _e[−][x] ≥_ 1 _− x_ for _x ≥_ 0, we get _π_ ( _a[∗]_ ) _≥_ 1 _− ϵ_ . 

_Proof of Proposition 4.2._ Fix an optimal trajectory _τ[∗]_ = ( _h[∗]_ 1 _[, a][∗]_ 1 _[, . . . , h][∗] T[, a][∗] T_[)][ and let] _[ h] t[∗]_[denote the history on this optimal] trajectory at step _t_ . Under the proposition assumption, 

**==> picture [378 x 11] intentionally omitted <==**

by Lemma A.2. Therefore the probability that a single rollout from _π_ ref exactly follows the optimal trajectory is 

**==> picture [361 x 30] intentionally omitted <==**

where we used[�] _[T] t_ =1 _[e][−][ϵ]_[sft][=] _[ e][−][T ϵ]_[sft][and the inequality] _[ e][−][x][≥]_[1] _[ −][x]_[ for] _[ x][ ≥]_[0][.] 

i.i.d. Now sample _G_ independent trajectories _τ_ 1 _, . . . , τG ∼ π_ ref . Then 

**==> picture [387 x 12] intentionally omitted <==**

On the event _{τ_ 1 = _· · ·_ = _τG}_ , we have _R_ ( _τ_ 1) = _· · ·_ = _R_ ( _τG_ ), hence _σg_ = 0 and _R_ ( _τj_ ) _− µg_ = 0 for every _j_ . Therefore _Aj_ = _[R] σ_[(] _g[τ][j]_ +[)] _ϵ[−]_ stab _[µ][g]_ = 0 for all _j_ , and the advantage-weighted GRPO policy-gradient term for that group, 

**==> picture [315 x 32] intentionally omitted <==**

is exactly zero. 

## **A.2. Proof of Proposition 4.3**

We first state the key lemmas used in this proof. 

**Lemma A.3** (Law of Total Variance) **.** _For random variables X and Y , the total variance of X decomposes as:_ 

**==> picture [338 x 25] intentionally omitted <==**

_Since the first term is non-negative, we have Var_ ( _X_ ) _≥ VarY_ (E[ _X|Y_ ]) _._ 

11 

**RC-GRPO: Reward-Conditioned Group Relative Policy Optimization for Multi-Turn Tool Calling Agents** 

**Lemma A.4** ¯ _G_ (Expected Group Second Central Moment) _G_ **.** _Let X_ 1 _, . . . , XG be i.i.d. with finite variance Var_ ( _X_ ) _. Define X_ = _G_[1] � _j_ =1 _[X][j][and][ S] G_[2][=] _G_[1] � _j_ =1[(] _[X][j][−][X]_[¯][)][2] _[.][Then]_ 

**==> picture [295 x 22] intentionally omitted <==**

_Proof._ Using _SG_[2][=] _G_[1] � _Gj_ =1 _[X] j_[2] _[−][X]_[¯][2][ and letting] _[ µ]_[ =][ E][[] _[X]_[]][, we have] 

**==> picture [449 x 25] intentionally omitted <==**

which yields E[ _SG_[2][] =] _[G] G[−]_[1][Var][(] _[X]_[)][.] 

_Proof of Proposition 4.3._ Let _r ∈{_ high _,_ low _}_ be sampled from _P_ sample with _p_ := _P_ sample( _r_ = high) _∈_ (0 _,_ 1). Let _τ ∼ π_ ref ( _· | r_ ) and define the bounded reward random variable _X_ := _R_ ( _τ_ ) _∈_ [0 _,_ 1]. Let _µh_ := E[ _X | r_ = high] and _µl_ := E[ _X | r_ = low]. 

By Lemma A.3 (law of total variance), 

**==> picture [351 x 13] intentionally omitted <==**

Under the proposition assumption _|µh − µl| ≥ ϵ_ , we obtain 

**==> picture [291 x 12] intentionally omitted <==**

Now draw a GRPO group by sampling _G_ i.i.d. pairs ( _rj, τj_ ) with _rj ∼ P_ sample and _τj ∼ π_ ref ( _· | rj_ ), and define _Xj_ := _R_ ( _τj_ ) and _σg_[2][:=] _G_[1] � _Gj_ =1[(] _[X][j][−][X]_[¯][)][2][ where] _[X]_[¯][=] _G_[1] � _Gj_ =1 _[X][j]_[.][By Lemma][ A.4][,] 

**==> picture [341 x 22] intentionally omitted <==**

Thus we can take _κ_ = _[G] G[−]_[1] _[p]_[(1] _[ −][p]_[)][.] 

## **B. The Details of the Dataset Formulations**

## **B.1. Berkeley Function Calling Leaderboard (BFCLv4)**

The Berkeley Function Calling Leaderboard (BFCLv4) (Yan et al., 2024) is a comprehensive benchmark designed to evaluate the tool-calling capabilities of Large Language Models. It encompasses a wide variety of APIs (e.g., Java, JavaScript, Python) and diverse scenarios. Our work primarily focuses on the **multi-turn dataset** section, which is specifically designed to test an agent’s ability to maintain context, handle state changes, and execute sequential tools to achieve a complex goal. 

**Benchmark Statistics.** The multi-turn subset consists of 200 high-quality, human-curated evaluation trajectories. Each trajectory involves multiple steps (typically 3-10 turns) where the agent must interact with a simulated environment. The primary domains include: 

- **GorillaFileSystem:** A simulated Linux file system supporting commands like ls, cd, grep, find, mv, etc. 

- **TwitterAPI:** A mock social media API for posting tweets, replying, and managing followers. 

- **MathAPI:** Utilities for statistical calculations (mean, standard deviation, logarithm). 

- **TicketAPI:** A system for managing support tickets (create, resolve, query). 

## B.1.1. DATA CURATION PIPELINE

We employ a systematic pipeline to construct aligned SFT, RCTP-FT, and RL datasets for BFCLv4 multi-turn evaluation. All datasets share the same ID-based train/test split (90%/10%) to ensure zero question overlap between training and evaluation. 

12 

**RC-GRPO: Reward-Conditioned Group Relative Policy Optimization for Multi-Turn Tool Calling Agents** 

**Stage 1: SFT and RCTP-FT Data.** _Source._ We derive training data from two complementary sources. Since the RCTP-FT training dataset uses an exact 1:1 expert-to-failure ratio (800:800), we set _p_ = 0 _._ 5 in Eq. 3. 

- **Expert Trajectories (800):** Extracted from the official BFCLv4 ground truth (possible ~~a~~ nswer/ files). These represent optimal execution paths verified by the benchmark maintainers across four multi-turn categories: base, long ~~c~~ ontext, miss ~~f~~ unc, and miss ~~p~~ aram (200 samples each). 

- **Failure Trajectories (800):** Collected via RL exploration rollouts using Qwen2.5-7B-Instruct. These capture diverse failure modes including incorrect tool selection, parameter errors, and premature termination. 

_Split._ We apply an ID-based split: 720 train / 80 test. This ensures that questions sharing the same numeric ID (which appear across multiple categories) are kept together in either train or test, preventing data leakage. 

_Format._ Both SFT and RCTP-FT datasets use OpenAI chat format with a combined task prompt (“Step 1: ... Step 2: ... Complete all the steps above using the available tools. Call done() when you have finished all tasks.”). The key distinction: 

- **SFT:** Expert trajectories only, no reward tokens. 

- **RCTP-FT:** Both expert and failure trajectories, with reward token appended to the first user message: [Reward Goal: <|high ~~r~~ eward|>] for success and [Reward Goal: <|low ~~r~~ eward|>] for failure. 

_Statistics._ Table 6 summarizes the curated data. The RCTP-FT dataset maintains an exact 50-50 balance between success and failure trajectories, which is essential for learning reward-conditioned generation. 

_Table 6._ SFT and RCTP-FT Dataset Statistics for BFCLv4 

| **Dataset**       | **Train** | **Test** | **Total** | **Success Rate** |
| ----------------- | --------- | -------- | --------- | ---------------- |
| SFT               | 720       | 80       | 800       | 100%             |
| RCTP-FT (success) | 720       | 80       | 800       | 100%             |
| RCTP-FT (failure) | 720       | 80       | 800       | 0%               |
| **RCTP-FT Total** | **1,440** | **160**  | **1,600** | **50%**          |

**Stage 2: RL Data.** _Source._ For online RL, we use minimal task pointers that reference the original BFCLv4 questions. The BFCL environment adapter constructs the full system prompt and combined task prompt at runtime, enabling dynamic interaction with the simulated environment. 

_Split._ We use the same ID-based split as Stage 1: 720 train / 80 test. Table 7 shows the distribution across categories. The per-category counts are not exactly 180/20 because the split operates at the ID level first, and samples sharing an ID inherit that assignment. 

_Table 7._ RL Data Train/Test Split by Category 

| **Category** | **Category** |          |             | **Train** | **Test** | **Total** |
| ------------ | ------------ | -------- | ----------- | --------- | -------- | --------- |
| multi        | ~~t~~urn     | ~~b~~ase |             | 182       | 18       | 200       |
| multi        | ~~t~~urn     | ~~l~~ong | ~~c~~ontext | 177       | 23       | 200       |
| multi        | ~~t~~urn     | ~~m~~iss | ~~f~~unc    | 183       | 17       | 200       |
| multi        | ~~t~~urn     | ~~m~~iss | ~~p~~aram   | 178       | 22       | 200       |
| **Total**    |              |          |             | **720**   | **80**   | **800**   |

_Format._ Each RL sample is a minimal task pointer: 

{ 

"conversations": [{"from": "human", "value": "[BFCL task: multi_turn_base_0]"}], "task_id": "multi_turn_base_0", 

"source_file": "BFCL_v4_multi_turn_base.json", 

"env_type": "bfcl" 

} 

13 

**RC-GRPO: Reward-Conditioned Group Relative Policy Optimization for Multi-Turn Tool Calling Agents** 

**Format Alignment.** All data phases enforce strict format alignment to ensure consistency across SFT, RCTP-FT, and RL: 

1. **Message Structure:** OpenAI chat format ( _{_ role, content, tool ~~c~~ alls _}_ ). 

2. **Combined Task Prompt:** User instructions are merged into a single “Step 1: ..., Step 2: ...” format. 

3. **Schema Consistency:** All assistant messages include an explicit tool ~~c~~ alls key (empty list if no calls). 

## B.1.2. DATA EXAMPLES

We provide examples to illustrate the data formats used in each training stage. 

**Multi-Turn Trajectory Example.** This example from multi ~~t~~ urn ~~b~~ ase ~~1~~ demonstrates a task requiring file system manipulation. During SFT/RCTP-FT, the model observes multi-turn user queries as separate turns. During RL, the queries are merged into a single combined task prompt. 

## **Task ID:** multi ~~t~~ urn ~~b~~ ase ~~1~~

**User Query 1:** “I am alex. Check if the current directory is under my name and list all the visible and hidden contents in the current directory now, please.” **Agent Action 1:** ls(a=True) **Observation 1:** _{_ "status": "success" _}_ **User Query 2:** “Go to workspace directory and move one of the ’log.txt’ files into a new directory ’archive’.” **Agent Action 2:** cd(folder="workspace") **Agent Action 3:** mv(source="log.txt", destination="archive") **User Query 3:** “Investigate within ’log.txt’ for the occurrence of the keyword ’Error’.” **Agent Action 4:** cd(folder="archive") **Agent Action 5:** grep(file name="log.txt", pattern="Error") 

**Reward-Conditioned Format Example.** For RCTP-FT, we augment trajectories with reward tokens. Below shows how the same task is formatted for high-reward (expert) and low-reward (failure) trajectories: 

## **RCTP-FT Input (High Reward):**

**User:** Find analysis ~~r~~ eport.csv and move it to ’archive’... [Reward Goal: <|high ~~r~~ eward|>] **Assistant:** mv(source="analysis ~~r~~ eport.csv", destination="archive") ... 

## **RCTP-FT Input (Low Reward):**

**User:** Find analysis ~~r~~ eport.csv and move it to ’archive’... [Reward Goal: <|low ~~r~~ eward|>] **Assistant:** cp(source="analysis ~~r~~ eport.csv", destination="archive") _(Copying instead of moving is a common failure mode)_ ... 

## **C. Model Details**

This appendix summarizes the exact model versions used in our experiments. 

## **C.1. Base Models (Open-Weights)**

We report the exact model identifiers in Table 8. 

14 

**RC-GRPO: Reward-Conditioned Group Relative Policy Optimization for Multi-Turn Tool Calling Agents** 

_Table 8._ Base model versions used in this paper. 

| **Model**             | **Version / Identifer**          |
| --------------------- | -------------------------------- |
| LLaMA-3.1-8B-Instruct | meta-llama/Llama-3.1-8B-Instruct |
| Qwen2.5-7B-Instruct   | Qwen/Qwen2.5-7B-Instruct         |

## **C.2. API Models**

We report the exact model identifiers in Table 9. 

_Table 9._ API model versions evaluated on BFCLv4 (validation). 

| **Model**    | **Version / Identifer**    |
| ------------ | -------------------------- |
| Opus-4.5     | claude-opus-4-5-20251101   |
| Sonnet-4.5   | claude-sonnet-4-5-20250929 |
| GLM-4.7      | glm-4.7                    |
| Gemini-3-Pro | gemini-3-pro-preview       |
| GPT-5.2      | gpt-5.2-2025-12-11         |

## **D. Formal Reward Function Definition**

This section provides the rigorous mathematical formulation of the trajectory-level reward function _R_ ( _τ_ ) used in RC-GRPO (see Sec. 3.3), followed by a concrete calculation example. 

## **D.1. Mathematical Formulation**

## D.1.1. NOTATION

We use the following notation: 

- _S_ final: The final state of the environment (API states, databases, etc.) after the agent’s trajectory _τ_ . 

- _S_ gold: The final state of the environment after executing the ground truth trajectory. 

- _A_ traj: The set of all tool calls executed by the agent in trajectory _τ_ . 

- _A_ gold: The set of all essential tool calls in the ground truth trajectory. 

- 1 [ _C_ ]: Indicator function (1 if condition _C_ is true, 0 otherwise). 

For BFCLv4, the total reward _R_ ( _τ_ ) is the product of a state consistency check and an action coverage check: 

**==> picture [289 x 11] intentionally omitted <==**

## D.1.2. REWARD COMPONENTS

**State Consistency (** _R_ **state).** This component verifies that the side effects of the agent’s actions match the ground truth. This is critical for tasks where different action sequences can yield the same valid outcome (e.g., creating a file). 

**==> picture [294 x 12] intentionally omitted <==**

In implementation, this involves comparing the hash or deep equality of the environment’s state dictionary. 

**Action Coverage (** _R_ **action).** This component ensures that all required actions were performed. Unlike strict sequential matching, this allows for reordering of independent commutative actions. 

**==> picture [352 x 11] intentionally omitted <==**

where Match( _a, a[∗]_ ) is true if and only if: 

15 

## **RC-GRPO: Reward-Conditioned Group Relative Policy Optimization for Multi-Turn Tool Calling Agents**

1. _a._ name = _a[∗] ._ name 

2. For every parameter _k, v_ in _a[∗] ._ args, _a._ args[ _k_ ] = _v_ . (The agent may provide extra optional parameters, but must match all required/golden parameters). 

## **D.2. Concrete Calculation Example**

Consider a task: “Move report.csv to /archive and delete temp.log.” 

## **Ground Truth (** _A_ **gold):**

1. mv(src="report.csv", dst="/archive") 

2. rm(path="temp.log") 

## **Scenario 1: Perfect Execution (Success)**

- Agent Actions: rm("temp.log"), then mv("report.csv", "/archive"). 

- _R_ state = 1 (Filesystem state matches gold). 

- _R_ action = 1 (Both mv and rm present with correct args, order ignored). 

- **Total Reward:** 1 _·_ 1 = 1. 

## **Scenario 2: Right Actions, Wrong State (Failure)**

- Agent Actions: mv("report.csv", "/archive"), rm("temp.log"), but then touch("temp.log"). 

- _R_ action = 1 (All essential actions executed). 

- _R_ state = 0 (temp.log exists in final state, but shouldn’t). 

- **Total Reward:** 0 _·_ 1 = 0. 

## **Scenario 3: Missing Action (Failure)**

- Agent Actions: Only mv("report.csv", "/archive"). 

- _R_ state = 0 (temp.log still exists). 

- _R_ action = 0 (Missing rm call). 

- **Total Reward:** 0 _·_ 0 = 0. 

## **E. Experimental Settings Details**

We conduct our experiments using 8 NVIDIA H200 GPUs. 

This section details the hyperparameter configurations for RC-GRPO (Table 10), RCTP-FT (Table 11), and the main baselines (Table 12). 

## **E.1. Proposed Method (RC-GRPO)**

We summarize the hyperparameter configurations for RC-GRPO (Table 10) and RCTP-FT (Table 11). 

Table 10 lists the hyperparameters used for the RC-GRPO experiments on BFCLv4. 

## **E.2. Baselines**

Table 12 summarizes the hyperparameter configurations for the baseline methods. 

16 

**RC-GRPO: Reward-Conditioned Group Relative Policy Optimization for Multi-Turn Tool Calling Agents** 

_Table 10._ Hyperparameter settings for RC-GRPO. 

| **Hyperparameter**  | **LLaMA-3.1-8B** | **Qwen2.5-7B** |
| ------------------- | ---------------- | -------------- |
| Learning Rate       | 1_×_10_−_6       | 1_×_10_−_6     |
| KL Coeffcient (_β_) | 0.1              | 0.1            |
| Group Size (_G_)    | 5                | 5              |
| Batch Size          | 256              | 256            |
| Clip Ratio          | 0.2              | 0.2            |
| Epochs              | 400              | 400            |

_Table 11._ Hyperparameter settings for RCTP-FT (reward-conditioned trajectory finetuning). 

| **Hyperparameter** |     | **LLaMA-3.1-8B** |            |     | **Qwen2.5-7B** |            |
| ------------------ | --- | ---------------- | ---------- | --- | -------------- | ---------- |
| Learning Rate      |     | 1_×_10_−_5       |            |     | 1_×_10_−_5     |            |
| Batch Size         |     | 16               |            |     | 16             |            |
| Epochs             |     | 5.0              |            |     | 5.0            |            |
| Reward Tokens      | <   | high             | ~~r~~eward | >,< | low            | ~~r~~eward |

_Table 12._ Hyperparameter settings for baseline methods. 

| **Hyperparameter**  | **LLaMA-3.1-8B** | **Qwen2.5-7B** |
| ------------------- | ---------------- | -------------- |
| **SFT**             |                  |                |
| Learning rate       | 1_×_10_−_5       | 1_×_10_−_5     |
| Batch size          | 16               | 16             |
| Epochs              | 2.0              | 2.0            |
| Optimizer           | AdamW            | AdamW          |
| **GRPO**            |                  |                |
| Learning rate       | 1_×_10_−_6       | 1_×_10_−_6     |
| Batch size          | 64               | 64             |
| Group size (_G_)    | 5                | 5              |
| KL coeffcient (_β_) | 0.1              | 0.1            |
| Clip ratio (_ϵ_)    | 0.2              | 0.2            |

17 
