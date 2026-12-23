# MotifLab presentation and Q&A guide

CENG461 · Group 18 · Week 14 · 25 December 2026

Allow 11–13 minutes for the 18 slides. Spend about two minutes on the problem, five on the methods, two to three on the results and two to three on the demo and conclusion. PowerPoint Presenter View includes Turkish prompts and short English explanations. Try each slide once using only the figure as a cue.

## Slide prompts

1. Point to the six colored letters.
2. Find the shared pattern in the three sequences.
3. Explain how synthetic DNA and real DNA answer different questions.
4. Read the three windows from left to right.
5. Show why the first and last windows have equal scores.
6. Point to the two tall bars and the selected window.
7. Add the weights of the two windows that start with C.
8. Follow the model diagram from left to right.
9. Point to G and explain why it gets the largest weight.
10. Compare the two starting positions.
11. Start with the equal PWM weights, then point to the 80% bar.
12. Compare the 98/2 and 55/45 predictions.
13. Point to the start of each colored region.
14. Compare 1 and 291 correct starts out of 360.
15. Show the two false positive rates on the right.
16. Read the FOXA1 row and discuss transfer to new factors.
17. Run Gibbs and the hybrid on the same MAX sequences.
18. Return to the starting position and suggest one next step.

## Live demo

1. Run `source .venv/bin/activate` and `python -m streamlit run app.py` from the project root.
2. Choose synthetic test data, MAX, a width of six bases and 24 sequences. Run M3. Show the consensus, predicted region and F1.
3. Run M6a or M6b on the same group. Use the filter to show an exact match and a missed region if available. Teal marks the prediction and purple marks the true region. A strong overall profile can still miss an individual site.
4. Open the experiment results and show the full independent test. Explain why the small demo can give a different ranking.
5. If the browser is unavailable, run `python main.py --method M6 --tf MAX` and use the saved charts in the slides.

## Biology and data

**1. What is a DNA motif?**

A motif is a short pattern linked to a biological function. A probability matrix describes which bases occur most often at each position.

**2. What are a TF and a TFBS?**

A transcription factor (TF) is a protein that helps control gene expression by binding to DNA. A transcription factor binding site (TFBS) is the DNA region where it binds.

**3. What do JASPAR and ENCODE provide?**

JASPAR provides binding profiles used to generate synthetic motifs. ENCODE provides ChIP-seq regions for testing on real DNA.

**4. Why use synthetic DNA?**

The generator records the motif start, width, mutations and true mask. This makes exact scoring possible. A ChIP-seq peak summit gives an approximate location.

**5. Why use the reverse complement?**

The two strands run in opposite directions. A pairs with T and C with G. For a sequence of length L, the interval [s, e) becomes [L − e, L − s). The model can average logits after aligning both orientations. Classical methods can scan both strands.

**6. How did you check for data leakage?**

Training, validation and test sets were separate. The recovered training data matched the checkpoint tensor hash. The 30,000 training sequences had no exact or reverse-complement matches in validation or test data. Independent detection used fixed profiles and thresholds at test time.

## Classical methods

**7. How many six-base windows fit in 128 bases?**

128 − 6 + 1 = 123. A dictionary stores observed words, so there is no need to generate all 4ᵏ possibilities.

**8. How do PFM, PPM and PWM differ?**

A PFM counts bases by column. A PPM converts counts to probabilities. A PWM scores each base against the background using `log₂(PPM(b,j) / B(b))`. Add the column scores to score a window.

**9. Why add a pseudocount?**

It gives an unseen base a positive probability. For a column with N observations, use `(count + α) / (N + 4α)`. The Gibbs experiments used α = 1.

**10. How does Gibbs sampling work?**

Choose one window per sequence. Leave one sequence out, build a profile from the others and score its possible starts. Normalize the weights 2^score, draw a new start and update the counts. Repeat and keep the best alignment by the PWM objective.

**11. Why sample a position?**

Sampling gives stronger candidates a higher chance while allowing the search to explore other positions.

**12. How does EM differ from Gibbs?**

EM gives every candidate a probability and builds a weighted count matrix. Gibbs draws one position per update. Both depend on their starting points and can settle near a local optimum.

**13. What are an iteration, a sweep and a restart?**

An iteration updates one sequence. A sweep is N updates for N sequences. A restart begins a new search. With 120 positives per factor, 600 updates equal five sweeps per restart. The benchmark used three restarts.

## Transformer and hybrid methods

**14. How do tokenization and embedding work?**

Tokenization assigns IDs from 0 to 4 to A, C, G, T and N. Embeddings turn tokens into learned vectors. Centered 1-, 3- and 5-mers give 16 + 24 + 24 = 64 features. A linear layer maps them to 96 features.

**15. What are queries, keys and values?**

Three learned projections produce Q, K and V. The model computes QKᵀ, scales by the square root of the key dimension and adds a relative position bias and mask. Softmax produces weights that mix the values into a context vector.

**16. Why use six attention heads?**

Each head has 96 / 6 = 16 features. Four heads see positions within 24 bases. Two see the full sequence. The model has three encoder blocks.

**17. How was the Transformer trained?**

Training used 30,000 synthetic sequences, batches of 128, AdamW and a learning rate of 0.0005. The loss covers segmentation, start, end, presence and consistency. Early stopping used validation segmentation loss. The seed 42 run lasted 16 epochs and selected epoch 8.

**18. What does M6a do?**

The model combines start, end and segmentation predictions into a probability distribution π over valid starts. The first restart uses the most likely start. Later restarts sample from π. With β = 0, Gibbs updates use only PWM scores.

**19. How does M6b change the score?**

`S = S_PWM + β log₂(max(π(s), 10⁻¹²))`. Sampling weights are proportional to 2^S. M6b uses β = 1. The Transformer stays frozen. The PWM objective selects the best alignment.

**20. How does M7 set the guidance strength?**

Confidence is the mean presence probability times one minus the mean normalized entropy. The model scales confidence between two thresholds using `f = clip((C − low)/(high − low), 0, 1)`. Guidance follows `β(t) = β_max × (f² + (f − f²) × exp(−at/T))`. Low confidence reduces guidance. A confident model can still be wrong.

**21. How do M6 and M7 handle sequences without a motif?**

Group discovery assumes one occurrence per sequence. For independent detection, a profile learned on training positives scans new sequences. A score below the validation threshold gives a negative prediction.

## Results and limitations

**22. What was the main result?**

M6b increased independent F1 from 0.6214 to 0.7356 compared with M5. The gain was 11.4 percentage points, with a 95% interval of 8.2 to 14.7 points from 2,000 paired bootstrap samples. Both reached 72.5% exact starts. M6b reduced false positives.

**23. Why is M2 strong?**

It uses the known JASPAR profile. Synthetic motifs came from the same source. M6 learns a shared profile. Similar scores alone cannot establish statistical equivalence.

**24. Which methods performed best across datasets?**

Independent synthetic F1 was 0.7356 for M6b, 0.6896 for MEME and 0.6289 for STREME. On eight real ENCODE factors, MEME reached a profile correlation of 0.9429 and M7 reached 0.9252.

**25. How well did the model transfer to new factors?**

EM outperformed M6 and M7 on real FOXA1 and GATA1 data. Across four new synthetic factors, M7 found 5.63% of exact starts and calibrated M7 found 1.46%. Training covered only three motif families.

**26. What did the CNN comparison show?**

The CNN had 452,020 parameters and the Transformer had 452,046. Both used the same 30,000 training sequences. Their F1 scores were 0.5423 and 0.6989 on original validation data, and 0.5471 and 0.7367 on biological validation data. Hardware and precision differed, and the CNN used one seed.

**27. What do the p-value and bootstrap tell us?**

A p-value measures how likely a result at least this extreme would be under the null hypothesis. For M6b versus M5 exact starts in the positive group, the raw p-value was 0.0241. After Holm correction it was 0.0724, above 0.05. The paired bootstrap estimates uncertainty by resampling matched examples while keeping the learned profiles fixed.

**28. What does r = 0.9252 mean?**

It is the mean Pearson correlation of aligned motif profiles for eight factors. It measures agreement with JASPAR. Exact genomic start accuracy requires separate location labels.

**29. What did the project implement and which resources did it use?**

The implementation covers classical methods, custom attention, hybrid integration, data preparation and evaluation. JASPAR and ENCODE provide data, PyTorch supports model training, and MEME and STREME provide external comparisons.

**30. What could improve the project?**

Train on more motif families, calibrate confidence on new factors, estimate motif width and allow zero or multiple sites. The current group search assumes a fixed width and one site per positive sequence.

## Final rehearsal

- Explain M1 through M4 in your own words.
- Find Q, K, V, matrix multiplication, softmax and context in [attention.py](../src/models/attention.py).
- Trace the prior, initialization and sampling loop in [transformer_guided_gibbs.py](../src/hybrid/transformer_guided_gibbs.py).
- Explain entropy, confidence and the guidance schedule in [adaptive_gibbs.py](../src/hybrid/adaptive_gibbs.py).
- Name the dataset split and metric for each result.
- Rehearse for at least ten minutes and answer five random questions aloud.
