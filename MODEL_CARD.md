# Model card: complaint triage V1

## What it does
Reads the narrative of a US consumer financial complaint and predicts which of 10 product teams should handle it. When the model's top probability is at or above 0.73 the complaint is auto-routed; otherwise it goes to a person.

## Model
- TF-IDF on word unigrams and bigrams (min_df 5, sublinear tf; 151,922 terms) feeding a multinomial logistic regression (C = 1, default class weights), in one scikit-learn pipeline.
- Explanations are exact for this model: a term's push towards a team is its tf-idf value times the team's coefficient for it.
- The app serves the model fitted in notebook 03. `python -m triage.pipeline all` rebuilds it from the raw batch and checks the rebuild against the published numbers: within 0.002 on each (macro-F1 0.650, 65.7% auto-routed, 93.4% right). The rebuild is not bit-identical because the solver stops at a slightly different point with newer numpy and scipy.
- Code in `src/triage/`, the analysis in `notebooks/01` to `06`.

## Data
- CFPB Consumer Complaint Database, Narratives Archive, batch `CCDB_Export_9_January_2025_through_February_2025.zip`: 811,019 complaints received January 1 to February 28, 2025, of which 265,405 (32.7%) have a narrative.
- Consumers choose to publish their narrative; the CFPB removes personal details before publishing (the `XXXX` marks). The model reads the text with those marks removed.
- Cleaning: drop texts filed under more than one product (175 texts), exact dedupe of cleaned text keeping the earliest, giving 138,042 complaints. Two products with fewer than 500 training complaints (Debt or credit management, Prepaid card) are folded into "Other".
- Label: the product the consumer picked when filing.

## How it was tested
Split by time, as it would be used: trained on January 1-24 (77,504), threshold chosen on January 25-31 (18,093), tested once on February (42,445). No identical text appears in two splits.

| | Validation (Jan 25-31) | Test (February) |
|---|---|---|
| Macro-F1 | 0.653 | 0.649 |
| Weighted F1 | 0.853 | 0.817 |
| Auto-routed at 0.73 | 72.6% | 65.5% |
| Accuracy of auto-routed | 95.1% | 93.4% |

The threshold was the lowest one reaching 95% accuracy on auto-routed validation complaints. On February it reached 93.4%, below the target, because the product mix shifted (money transfer complaints were 23.5% of training data and 6.8% of February).

Majority-class baseline on validation: macro-F1 0.078. Sentence embeddings (all-MiniLM-L6-v2) with logistic regression scored macro-F1 0.598 on validation, below TF-IDF on every product.

## Where it is weak
- Small teams: payday and personal loans (F1 0.35 on test) and "Other" (0.28) are mostly routed to bigger teams.
- Complaints about two products, such as a collection account on a credit report. Of 30 confident mistakes read by hand, 13 were about two products and 7 looked filed under the wrong product.
- Company names carry much of the weight (Experian, Zelle, Nelnet), so a new company or a renamed product would hurt it.

## Limits
- Narratives are opt-in, so they are not a random sample of complaints.
- Labels are chosen by consumers and are noisy.
- One two-month batch, US only. The CFPB changed its product list in 2026; newer complaints would need relabelling.
- Near-duplicate template complaints survive exact dedupe and may flatter the scores.

## Intended use
A portfolio demonstration of routing with a confidence threshold. It is not used to handle real complaints.

## Credits
Complaint data: US Consumer Financial Protection Bureau, Consumer Complaint Database (public). The 40 sample complaints in the app are February 2025 test complaints, shown with the CFPB's redactions.
