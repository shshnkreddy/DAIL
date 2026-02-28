# On Discovering Algorithms for Adversarial Imitation Learning
**Authors:** Shashank Reddy Chirra, Jayden Teoh, Praveen Paruchuri, Pradeep Varakantham

![Reward Functions](assets/reward_functions_page-0001.jpg)

## Abstract
Adversarial Imitation Learning (AIL) methods, while effective in settings with limited expert demonstrations, are often considered unstable. These approaches typically decompose into two components: Density Ratio (DR) estimation $\frac{\rho_E}{\rho_{\pi}}$, where a discriminator estimates the relative occupancy of state-action pairs under the policy versus the expert; and Reward Assignment (RA), where this ratio is transformed into a reward signal used to train the policy. While significant research has focused on improving density estimation, the role of reward assignment in influencing training dynamics and final policy performance has been largely overlooked. RA functions in AIL are typically derived from divergence minimization objectives, relying heavily on human design and ingenuity. In this work, we take a different approach: we investigate the discovery of data-driven RA functions, i.e, based directly on the performance of the resulting imitation policy. To this end, we leverage an LLM-guided evolutionary framework that efficiently explores the space of RA functions, yielding _Discovered Adversarial Imitation Learning_ (DAIL), the first meta-learnt AIL algorithm. Remarkably, DAIL generalises across unseen environments and policy optimization algorithms, outperforming the current state-of-the-art of _human-designed_  baselines. Finally, we analyse why DAIL leads to more stable training, offering novel insights into the role of RA functions in the stability of AIL.

## Installation
1. Clone the repo:
   ```bash
   git clone https://github.com/shshnkreddy/DAIL.git
   ```

2. Install [uv](https://github.com/astral-sh/uv) (if not already installed):
   ```bash
   pip install uv
   ```

3. Create and activate a virtual environment:
   ```bash
   uv venv .venv
   source .venv/bin/activate
   ```

4. Install required dependencies:
   ```bash
   cd DAIL
   uv pip install -e .
   ```

## Setting Up Your OpenAI API Key
To run the LLM evolution, you need to provide your API key:

1. Create a file: `src/llm_utils/api_key.py`
2. Add the line:
   ```python
   OPEN_AI_API_KEY = "sk-..."
   ```

## Run Experiments
```python
python src/minatar_il_ppo.py
```
*Note:* Use 2 GPUs when running IL experiments on Brax.

## Contact
Email: shshnkreddy@gmail.com

## Credits
This work builds on the following great projects:
- [PureJaxRL](https://github.com/luchris429/purejaxrl)
- [Brax](https://github.com/google/brax)
- [Gymnax](https://github.com/RobertTLange/gymnax)

## Citation
If you use this work, please cite:
```
@inproceedings{
	chirra2026on,
	title={On Discovering Algorithms for Adversarial Imitation Learning},
	author={Shashank Reddy Chirra and Jayden Teoh and Praveen Paruchuri and Pradeep Varakantham},
	booktitle={The Fourteenth International Conference on Learning Representations},
	year={2026},
	url={https://openreview.net/forum?id=hPz3doftL4}
}
```
