---
title: "Source library index"
type: index
status: active
created: 2026-11-11
updated: 2026-12-11
source: "PDF inventory in docs/"
---

# Source library

The single index for the source documents in `docs/`. PDFs are grouped by topic; each link opens
the file directly. Subdirectory notes, drafts, matrices, and snapshots have been removed.
Research PDFs use `SurnameYear - Full Title.pdf`, with a compound surname keeping its spaces
(`Ogier du Terrail2023 - …`) and a colon in the title written as ` - `, because Windows cannot store a
colon in a file name; the unattributed course handout retains its descriptive name.

## Tracing the thesis through the code

[`plan/16-traceability.md`](plan/16-traceability.md) leads from each research question to its thesis section, code, check and
result, with a diagram for every finished part, and lists what was added to the original plan. It is a guide, not a source.

## Write-ups for the thesis

[`thesis-additions/`](thesis-additions/README.md) holds explanations and draft text for work that may be added to
the thesis, such as the [sensitivity run with real-world noise](thesis-additions/noisy-sensitivity-run.md) and the
[class-weighted loss](thesis-additions/class-weighted-loss.md). They
are notes, not sources, so they are not counted below.

## Setting up on Windows

[`run-experiments.md`](run-experiments.md) says how to run a whole experiment on your own computer.
[`windows-setup.md`](windows-setup.md) takes a new Windows computer to a first run. It is a guide, not a source.

## Bibliography

`docs/literature/references.bib` is generated, never hand-edited. It is exported from the
**Thesis_BJY** Zotero group library (id `6767052`) by `scripts/refresh-references.py`, which needs
Zotero running with the local API enabled and Better BibTeX installed. Entries are grouped by
collection (the same topic tree as the folders below), then by first author and year within each
group; citation keys come from Better BibTeX, so they stay stable across exports. Re-run the script
after adding or fixing items in Zotero.

The script takes no arguments and always writes `docs/literature/references.bib`, resolved from the
repository root rather than from the caller's directory. Run it from the repository root so `uv run`
finds the project environment:

```bash
uv run python scripts/refresh-references.py
```

If Zotero cannot be reached, or no entry renders at all, it exits with an error and leaves the
existing `.bib` untouched. A single item that yields no BibTeX is handled differently: it is skipped
with a `warning:` line on stderr and the file **is** rewritten without that entry, so read the warnings
rather than assuming the export is complete.

**126 source PDFs across 17 categories.** The only other PDF under `docs/` is the compiled
`spec/technical-spec.pdf`, which is a build artifact and not part of this index.

## How the literature was identified

`literature/method/01-method.md` records which sources were searched, with which strings and filters
and on what date, the criteria each work the review relies on was admitted under, and what the search
did not find. The three logs beside it are held to the same standard as this index:
`make literature-check` fails when a log disagrees with the stored search responses or when a PDF
listed here has no row in the screening log.

To add a work to the review, the steps and the order are in
`literature/method/02-adding-a-reference.md`; that page also lists what the check says when a step is
skipped.

## Categories

| Category | PDFs |
|---|---|
| [federated-learning/applications](#federated-learningapplications) | 9 |
| [federated-learning/clustering](#federated-learningclustering) | 4 |
| [federated-learning/connectivity-and-offline](#federated-learningconnectivity-and-offline) | 12 |
| [federated-learning/fairness-and-equity](#federated-learningfairness-and-equity) | 3 |
| [federated-learning/foundations](#federated-learningfoundations) | 3 |
| [federated-learning/heterogeneous-fl](#federated-learningheterogeneous-fl) | 6 |
| [federated-learning/horizontal-fl](#federated-learninghorizontal-fl) | 4 |
| [federated-learning/low-volume-clients](#federated-learninglow-volume-clients) | 4 |
| [federated-learning/optimization](#federated-learningoptimization) | 4 |
| [federated-learning/personalization](#federated-learningpersonalization) | 5 |
| [federated-learning/platforms](#federated-learningplatforms) | 5 |
| [federated-learning/privacy-and-security](#federated-learningprivacy-and-security) | 3 |
| [federated-learning/selection-and-inclusion](#federated-learningselection-and-inclusion) | 18 |
| [interoperability](#interoperability) | 12 |
| [literature/methods](#literaturemethods) | 17 |
| [literature](#literature) | 16 |
| [reference](#reference) | 1 |

## federated-learning/applications

- [Bakas2026 - Federated Learning in Healthcare: From Research to Real-World Deployment](federated-learning/applications/pdf/Bakas2026%20-%20Federated%20Learning%20in%20Healthcare%20-%20From%20Research%20to%20Real-World%20Deployment.pdf)
- [Bapatla2023 - FortiRx 2.0: Smart Privacy-Preserved Demand Forecasting of Prescription Drugs in Healthcare-CPS](federated-learning/applications/pdf/Bapatla2023%20-%20FortiRx%202.0%20-%20Smart%20Privacy-Preserved%20Demand%20Forecasting%20of%20Prescription%20Drugs%20in%20Healthcare-CPS.pdf)
- [Chaddad2024 - Federated Learning for Healthcare Applications](federated-learning/applications/pdf/Chaddad2024%20-%20Federated%20Learning%20for%20Healthcare%20Applications.pdf)
- [Crowson2022 - A systematic review of federated learning applications for biomedical data](federated-learning/applications/pdf/Crowson2022%20-%20A%20systematic%20review%20of%20federated%20learning%20applications%20for%20biomedical%20data.pdf)
- [Joshi2022 - Federated Learning for Healthcare Domain - Pipeline, Applications and Challenges](federated-learning/applications/pdf/Joshi2022%20-%20Federated%20Learning%20for%20Healthcare%20Domain%20-%20Pipeline%2C%20Applications%20and%20Challenges.pdf)
- [Li2025 - From challenges and pitfalls to recommendations and opportunities: Implementing federated learning in healthcare](federated-learning/applications/pdf/Li2025%20-%20From%20challenges%20and%20pitfalls%20to%20recommendations%20and%20opportunities%20-%20Implementing%20federated%20learning%20in%20healthcare.pdf)
- [Mirugwe2026 - Secure and Efficient Federated Learning for Predictive Modeling in Resource-Constrained Healthcare Systems](federated-learning/applications/pdf/Mirugwe2026%20-%20Secure%20and%20Efficient%20Federated%20Learning%20for%20Predictive%20Modeling%20in%20Resource-Constrained%20Healthcare%20Systems.pdf) (Medinformatics 3(2), 2026; https://doi.org/10.47852/bonviewmedin52027621)
- [Nasajpour2025 - Federated Learning in Smart Healthcare: A Survey of Applications, Challenges, and Future Directions](federated-learning/applications/pdf/Nasajpour2025%20-%20Federated%20Learning%20in%20Smart%20Healthcare%20-%20A%20Survey%20of%20Applications%2C%20Challenges%2C%20and%20Future%20Directions.pdf)
- [Shah2025 - Federated Learning in Public Health: A Systematic Review of Decentralized, Equitable, and Secure Disease Prevention Approaches](federated-learning/applications/pdf/Shah2025%20-%20Federated%20Learning%20in%20Public%20Health%20-%20A%20Systematic%20Review%20of%20Decentralized%2C%20Equitable%2C%20and%20Secure%20Disease%20Prevention%20Approaches.pdf)

## federated-learning/clustering

- [Ghosh2020 - An Efficient Framework for Clustered Federated Learning](federated-learning/clustering/pdf/Ghosh2020%20-%20An%20Efficient%20Framework%20for%20Clustered%20Federated%20Learning.pdf)
- [Marfoq2021 - Federated Multi-Task Learning under a Mixture of Distributions](federated-learning/clustering/pdf/Marfoq2021%20-%20Federated%20Multi-Task%20Learning%20under%20a%20Mixture%20of%20Distributions.pdf)
- [Morafah2022 - FLIS: Clustered Federated Learning via Inference Similarity for Non-IID Data Distribution](federated-learning/clustering/pdf/Morafah2022%20-%20FLIS%20-%20Clustered%20Federated%20Learning%20via%20Inference%20Similarity%20for%20Non-IID%20Data%20Distribution.pdf)
- [Sattler2019 - Clustered Federated Learning: Model-Agnostic Distributed Multi-Task Optimization under Privacy Constraints](federated-learning/clustering/pdf/Sattler2019%20-%20Clustered%20Federated%20Learning%20-%20Model-Agnostic%20Distributed%20Multi-Task%20Optimization%20under%20Privacy%20Constraints.pdf)

## federated-learning/connectivity-and-offline

- [Caldas2018 - LEAF: A Benchmark for Federated Settings](federated-learning/connectivity-and-offline/pdf/Caldas2018%20-%20LEAF%20-%20A%20Benchmark%20for%20Federated%20Settings.pdf)
- [Chukwu2022 - Electricity, Computing Hardware, and Internet Infrastructures in Health Facilities in Sierra Leone: Field Mapping Study](federated-learning/connectivity-and-offline/pdf/Chukwu2022%20-%20Electricity%2C%20Computing%20Hardware%2C%20and%20Internet%20Infrastructures%20in%20Health%20Facilities%20in%20Sierra%20Leone%20-%20Field%20Mapping%20Study.pdf)
- [Kenny2020 - Design and implementation of a mobile health electronic data capture platform that functions in fully-disconnected settings: a pilot study in rural Liberia](federated-learning/connectivity-and-offline/pdf/Kenny2020%20-%20Design%20and%20implementation%20of%20a%20mobile%20health%20electronic%20data%20capture%20platform%20that%20functions%20in%20fully-disconnected%20settings%20-%20a%20pilot%20study%20in%20rural%20Liberia.pdf)
- [King2014 - Electronic data capture in a rural African setting: evaluating experiences with different systems in Malawi](federated-learning/connectivity-and-offline/pdf/King2014%20-%20Electronic%20data%20capture%20in%20a%20rural%20African%20setting%20-%20evaluating%20experiences%20with%20different%20systems%20in%20Malawi.pdf)
- [Lai2022 - FedScale: Benchmarking Model and System Performance of Federated Learning at Scale](federated-learning/connectivity-and-offline/pdf/Lai2022%20-%20FedScale%20-%20Benchmarking%20Model%20and%20System%20Performance%20of%20Federated%20Learning%20at%20Scale.pdf)
- [Liu2022 - Modeling and Analysis of Intermittent Federated Learning Over Cellular-Connected UAV Networks](federated-learning/connectivity-and-offline/pdf/Liu2022%20-%20Modeling%20and%20Analysis%20of%20Intermittent%20Federated%20Learning%20Over%20Cellular-Connected%20UAV%20Networks.pdf)
- [Parasnis2023 - Connectivity-Aware Semi-Decentralized Federated Learning over Time-Varying D2D Networks](federated-learning/connectivity-and-offline/pdf/Parasnis2023%20-%20Connectivity-Aware%20Semi-Decentralized%20Federated%20Learning%20over%20Time-Varying%20D2D%20Networks.pdf)
- [Scherr2020 - Evaluating Network Readiness for mHealth Interventions Using the Beacon Mobile Phone App: Application Development and Validation Study](federated-learning/connectivity-and-offline/pdf/Scherr2020%20-%20Evaluating%20Network%20Readiness%20for%20mHealth%20Interventions%20Using%20the%20Beacon%20Mobile%20Phone%20App%20-%20Application%20Development%20and%20Validation%20Study.pdf)
- [Shin2022 - FedBalancer: Data and Pace Control for Efficient Federated Learning on Heterogeneous Clients](federated-learning/connectivity-and-offline/pdf/Shin2022%20-%20FedBalancer%20-%20Data%20and%20Pace%20Control%20for%20Efficient%20Federated%20Learning%20on%20Heterogeneous%20Clients.pdf)
- [Siedner2012 - Optimizing Network Connectivity for Mobile Health Technologies in sub-Saharan Africa](federated-learning/connectivity-and-offline/pdf/Siedner2012%20-%20Optimizing%20Network%20Connectivity%20for%20Mobile%20Health%20Technologies%20in%20sub-Saharan%20Africa.pdf)
- [Yang2024 - FLASH: Heterogeneity-Aware Federated Learning at Scale](federated-learning/connectivity-and-offline/pdf/Yang2024%20-%20FLASH%20-%20Heterogeneity-Aware%20Federated%20Learning%20at%20Scale.pdf)
- [Yemini2022 - Robust Federated Learning with Connectivity Failures: A Semi-Decentralized Framework with Collaborative Relaying](federated-learning/connectivity-and-offline/pdf/Yemini2022%20-%20Robust%20Federated%20Learning%20with%20Connectivity%20Failures%20-%20A%20Semi-Decentralized%20Framework%20with%20Collaborative%20Relaying.pdf)

## federated-learning/fairness-and-equity

- [Chouldechova2017 - Fair prediction with disparate impact: A study of bias in recidivism prediction instruments](federated-learning/fairness-and-equity/pdf/Chouldechova2017%20-%20Fair%20prediction%20with%20disparate%20impact%20-%20A%20study%20of%20bias%20in%20recidivism%20prediction%20instruments.pdf)
- [Obermeyer2019 - Dissecting racial bias in an algorithm used to manage the health of populations](federated-learning/fairness-and-equity/pdf/Obermeyer2019%20-%20Dissecting%20racial%20bias%20in%20an%20algorithm%20used%20to%20manage%20the%20health%20of%20populations.pdf)
- [Verma2018 - Fairness Definitions Explained](federated-learning/fairness-and-equity/pdf/Verma2018%20-%20Fairness%20Definitions%20Explained.pdf)

## federated-learning/foundations

- [Kairouz2021 - Advances and Open Problems in Federated Learning](federated-learning/foundations/pdf/Kairouz2021%20-%20Advances%20and%20Open%20Problems%20in%20Federated%20Learning.pdf)
- [Konečný2016 - Federated Learning: Strategies for Improving Communication Efficiency](federated-learning/foundations/pdf/Kone%C4%8Dn%C3%BD2016%20-%20Federated%20Learning%20-%20Strategies%20for%20Improving%20Communication%20Efficiency.pdf)
- [McMahan2017 - Communication-Efficient Learning of Deep Networks from Decentralized Data](federated-learning/foundations/pdf/McMahan2017%20-%20Communication-Efficient%20Learning%20of%20Deep%20Networks%20from%20Decentralized%20Data.pdf)

## federated-learning/heterogeneous-fl

- [Gao2022 - A Survey on Heterogeneous Federated Learning](federated-learning/heterogeneous-fl/pdf/Gao2022%20-%20A%20Survey%20on%20Heterogeneous%20Federated%20Learning.pdf)
- [Hsu2019 - Measuring the Effects of Non-Identical Data Distribution for Federated Visual Classification](federated-learning/heterogeneous-fl/pdf/Hsu2019%20-%20Measuring%20the%20Effects%20of%20Non-Identical%20Data%20Distribution%20for%20Federated%20Visual%20Classification.pdf)
- [Karimireddy2020 - SCAFFOLD: Stochastic Controlled Averaging for Federated Learning](federated-learning/heterogeneous-fl/pdf/Karimireddy2020%20-%20SCAFFOLD%20-%20Stochastic%20Controlled%20Averaging%20for%20Federated%20Learning.pdf)
- [Li2020 - Federated Optimization in Heterogeneous Networks](federated-learning/heterogeneous-fl/pdf/Li2020%20-%20Federated%20Optimization%20in%20Heterogeneous%20Networks.pdf)
- [Mu2023 - FedProc: Prototypical Contrastive Federated Learning on Non-IID data](federated-learning/heterogeneous-fl/pdf/Mu2023%20-%20FedProc%20-%20Prototypical%20Contrastive%20Federated%20Learning%20on%20Non-IID%20data.pdf)
- [Zhao2018 - Federated Learning with Non-IID Data](federated-learning/heterogeneous-fl/pdf/Zhao2018%20-%20Federated%20Learning%20with%20Non-IID%20Data.pdf)

## federated-learning/horizontal-fl

- [Huang2022 - Cross-Silo Federated Learning: Challenges and Opportunities](federated-learning/horizontal-fl/pdf/Huang2022%20-%20Cross-Silo%20Federated%20Learning%20-%20Challenges%20and%20Opportunities.pdf)
- [Li2020 - Federated Learning: Challenges, Methods, and Future Directions](federated-learning/horizontal-fl/pdf/Li2020%20-%20Federated%20Learning%20-%20Challenges%2C%20Methods%2C%20and%20Future%20Directions.pdf)
- [Liu2022 - From Distributed Machine Learning to Federated Learning: A Survey](federated-learning/horizontal-fl/pdf/Liu2022%20-%20From%20Distributed%20Machine%20Learning%20to%20Federated%20Learning%20-%20A%20Survey.pdf)
- [Ogier du Terrail2023 - FLamby: Datasets and Benchmarks for Cross-Silo Federated Learning in Realistic Healthcare Settings](federated-learning/horizontal-fl/pdf/Ogier%20du%20Terrail2023%20-%20FLamby%20-%20Datasets%20and%20Benchmarks%20for%20Cross-Silo%20Federated%20Learning%20in%20Realistic%20Healthcare%20Settings.pdf)

## federated-learning/low-volume-clients

- [Achituve2021 - Personalized Federated Learning with Gaussian Processes](federated-learning/low-volume-clients/pdf/Achituve2021%20-%20Personalized%20Federated%20Learning%20with%20Gaussian%20Processes.pdf)
- [Hauschild2022 - Federated Random Forests can improve local performance of predictive models for various healthcare applications](federated-learning/low-volume-clients/pdf/Hauschild2022%20-%20Federated%20Random%20Forests%20can%20improve%20local%20performance%20of%20predictive%20models%20for%20various%20healthcare%20applications.pdf)
- [Li2022 - Federated Learning on Non-IID Data Silos: An Experimental Study](federated-learning/low-volume-clients/pdf/Li2022%20-%20Federated%20Learning%20on%20Non-IID%20Data%20Silos%20-%20An%20Experimental%20Study.pdf)
- [Zhuang2023 - Optimizing Performance of Federated Person Re-identification: Benchmarking and Analysis](federated-learning/low-volume-clients/pdf/Zhuang2023%20-%20Optimizing%20Performance%20of%20Federated%20Person%20Re-identification%20-%20Benchmarking%20and%20Analysis.pdf)

## federated-learning/optimization

- [Nguyen2022 - Federated Learning with Buffered Asynchronous Aggregation](federated-learning/optimization/pdf/Nguyen2022%20-%20Federated%20Learning%20with%20Buffered%20Asynchronous%20Aggregation.pdf)
- [Reddi2021 - Adaptive Federated Optimization](federated-learning/optimization/pdf/Reddi2021%20-%20Adaptive%20Federated%20Optimization.pdf)
- [Wang2020 - Tackling the Objective Inconsistency Problem in Heterogeneous Federated Optimization](federated-learning/optimization/pdf/Wang2020%20-%20Tackling%20the%20Objective%20Inconsistency%20Problem%20in%20Heterogeneous%20Federated%20Optimization.pdf)
- [Wang2021 - A Field Guide to Federated Optimization](federated-learning/optimization/pdf/Wang2021%20-%20A%20Field%20Guide%20to%20Federated%20Optimization.pdf)

## federated-learning/personalization

- [Dinh2020 - Personalized Federated Learning with Moreau Envelopes](federated-learning/personalization/pdf/Dinh2020%20-%20Personalized%20Federated%20Learning%20with%20Moreau%20Envelopes.pdf)
- [Fallah2020 - Personalized Federated Learning: A Meta-Learning Approach](federated-learning/personalization/pdf/Fallah2020%20-%20Personalized%20Federated%20Learning%20-%20A%20Meta-Learning%20Approach.pdf)
- [Jiang2019 - Improving Federated Learning Personalization via Model Agnostic Meta Learning](federated-learning/personalization/pdf/Jiang2019%20-%20Improving%20Federated%20Learning%20Personalization%20via%20Model%20Agnostic%20Meta%20Learning.pdf)
- [Li2021 - Ditto: Fair and Robust Federated Learning Through Personalization](federated-learning/personalization/pdf/Li2021%20-%20Ditto%20-%20Fair%20and%20Robust%20Federated%20Learning%20Through%20Personalization.pdf)
- [Li2021 - FedBN: Federated Learning on Non-IID Features via Local Batch Normalization](federated-learning/personalization/pdf/Li2021%20-%20FedBN%20-%20Federated%20Learning%20on%20Non-IID%20Features%20via%20Local%20Batch%20Normalization.pdf)

## federated-learning/platforms

- [Beutel2022 - Flower: A Friendly Federated Learning Framework](federated-learning/platforms/pdf/Beutel2022%20-%20Flower%20-%20A%20Friendly%20Federated%20Learning%20Framework.pdf)
- [Bonawitz2019 - Towards Federated Learning at Scale: System Design](federated-learning/platforms/pdf/Bonawitz2019%20-%20Towards%20Federated%20Learning%20at%20Scale%20-%20System%20Design.pdf)
- [Hidalgo-Izquierdo2026 - Semi-asynchronous Federated Learning in Flower: Framework Extension and Performance Assessment](federated-learning/platforms/pdf/Hidalgo-Izquierdo2026%20-%20Semi-asynchronous%20Federated%20Learning%20in%20Flower%20-%20Framework%20Extension%20and%20Performance%20Assessment.pdf)
- [McMurry2024 - Cumulus: A federated EHR-based learning system powered by FHIR and AI](federated-learning/platforms/pdf/McMurry2024%20-%20Cumulus%20-%20A%20federated%20EHR-based%20learning%20system%20powered%20by%20FHIR%20and%20AI.pdf)
- [Mullie2024 - CODA: an open-source platform for federated analysis and machine learning on distributed healthcare data](federated-learning/platforms/pdf/Mullie2024%20-%20CODA%20-%20an%20open-source%20platform%20for%20federated%20analysis%20and%20machine%20learning%20on%20distributed%20healthcare%20data.pdf)

## federated-learning/privacy-and-security

- [Abadi2016 - Deep Learning with Differential Privacy](federated-learning/privacy-and-security/pdf/Abadi2016%20-%20Deep%20Learning%20with%20Differential%20Privacy.pdf)
- [Bagdasaryan2019 - How To Backdoor Federated Learning](federated-learning/privacy-and-security/pdf/Bagdasaryan2019%20-%20How%20To%20Backdoor%20Federated%20Learning.pdf)
- [Bonawitz2017 - Practical Secure Aggregation for Federated Learning on User-Held Data](federated-learning/privacy-and-security/pdf/Bonawitz2017%20-%20Practical%20Secure%20Aggregation%20for%20Federated%20Learning%20on%20User-Held%20Data.pdf)

## federated-learning/selection-and-inclusion

- [Behfar2026 - Cumulative Utility Parity for Fair Federated Learning under Intermittent Client Participation](federated-learning/selection-and-inclusion/pdf/Behfar2026%20-%20Cumulative%20Utility%20Parity%20for%20Fair%20Federated%20Learning%20under%20Intermittent%20Client%20Participation.pdf)
- [Chai2020 - TiFL: A Tier-based Federated Learning System](federated-learning/selection-and-inclusion/pdf/Chai2020%20-%20TiFL%20-%20A%20Tier-based%20Federated%20Learning%20System.pdf)
- [Cho2020 - Client Selection in Federated Learning: Convergence Analysis and Power-of-Choice Selection Strategies](federated-learning/selection-and-inclusion/pdf/Cho2020%20-%20Client%20Selection%20in%20Federated%20Learning%20-%20Convergence%20Analysis%20and%20Power-of-Choice%20Selection%20Strategies.pdf)
- [Fu2023 - Client Selection in Federated Learning: Principles, Challenges, and Opportunities](federated-learning/selection-and-inclusion/pdf/Fu2023%20-%20Client%20Selection%20in%20Federated%20Learning%20-%20Principles%2C%20Challenges%2C%20and%20Opportunities.pdf)
- [Gu2021 - Fast Federated Learning in the Presence of Arbitrary Device Unavailability](federated-learning/selection-and-inclusion/pdf/Gu2021%20-%20Fast%20Federated%20Learning%20in%20the%20Presence%20of%20Arbitrary%20Device%20Unavailability.pdf)
- [Huang2021 - An Efficiency-boosting Client Selection Scheme for Federated Learning with Fairness Guarantee](federated-learning/selection-and-inclusion/pdf/Huang2021%20-%20An%20Efficiency-boosting%20Client%20Selection%20Scheme%20for%20Federated%20Learning%20with%20Fairness%20Guarantee.pdf)
- [Huang2022 - Stochastic Client Selection for Federated Learning With Volatile Clients](federated-learning/selection-and-inclusion/pdf/Huang2022%20-%20Stochastic%20Client%20Selection%20for%20Federated%20Learning%20With%20Volatile%20Clients.pdf)
- [Lai2021 - Oort: Efficient Federated Learning via Guided Participant Selection](federated-learning/selection-and-inclusion/pdf/Lai2021%20-%20Oort%20-%20Efficient%20Federated%20Learning%20via%20Guided%20Participant%20Selection.pdf)
- [Li2020 - Fair Resource Allocation in Federated Learning](federated-learning/selection-and-inclusion/pdf/Li2020%20-%20Fair%20Resource%20Allocation%20in%20Federated%20Learning.pdf)
- [Mohri2019 - Agnostic Federated Learning](federated-learning/selection-and-inclusion/pdf/Mohri2019%20-%20Agnostic%20Federated%20Learning.pdf)
- [Nishio2019 - Client Selection for Federated Learning with Heterogeneous Resources in Mobile Edge](federated-learning/selection-and-inclusion/pdf/Nishio2019%20-%20Client%20Selection%20for%20Federated%20Learning%20with%20Heterogeneous%20Resources%20in%20Mobile%20Edge.pdf)
- [Ribero2022 - Federated Learning Under Intermittent Client Availability and Time-Varying Communication Constraints](federated-learning/selection-and-inclusion/pdf/Ribero2022%20-%20Federated%20Learning%20Under%20Intermittent%20Client%20Availability%20and%20Time-Varying%20Communication%20Constraints.pdf)
- [Shi2023 - Fairness-Aware Client Selection for Federated Learning](federated-learning/selection-and-inclusion/pdf/Shi2023%20-%20Fairness-Aware%20Client%20Selection%20for%20Federated%20Learning.pdf)
- [Smestad2023 - A Systematic Literature Review on Client Selection in Federated Learning](federated-learning/selection-and-inclusion/pdf/Smestad2023%20-%20A%20Systematic%20Literature%20Review%20on%20Client%20Selection%20in%20Federated%20Learning.pdf)
- [Soltani2022 - A Survey on Participant Selection for Federated Learning in Mobile Networks](federated-learning/selection-and-inclusion/pdf/Soltani2022%20-%20A%20Survey%20on%20Participant%20Selection%20for%20Federated%20Learning%20in%20Mobile%20Networks.pdf)
- [Wang2021 - Federated Learning with Fair Averaging](federated-learning/selection-and-inclusion/pdf/Wang2021%20-%20Federated%20Learning%20with%20Fair%20Averaging.pdf)
- [Zhu2022b - Client Selection for Asynchronous Federated Learning with Fairness Consideration](federated-learning/selection-and-inclusion/pdf/Zhu2022b%20-%20Client%20Selection%20for%20Asynchronous%20Federated%20Learning%20with%20Fairness%20Consideration.pdf)
- [Zhu2023a - Online Client Selection for Asynchronous Federated Learning With Fairness Consideration](federated-learning/selection-and-inclusion/pdf/Zhu2023a%20-%20Online%20Client%20Selection%20for%20Asynchronous%20Federated%20Learning%20With%20Fairness%20Consideration.pdf)

## interoperability

- [Akhmetov2025 - Enhancing healthcare data privacy and interoperability with federated learning](interoperability/pdf/Akhmetov2025%20-%20Enhancing%20healthcare%20data%20privacy%20and%20interoperability%20with%20federated%20learning.pdf)
- [Antonio2025 - Free Wi-Fi project extends to more upland barangays in Iligan](interoperability/pdf/Antonio2025%20-%20Free%20Wi-Fi%20project%20extends%20to%20more%20upland%20barangays%20in%20Iligan.pdf) (PIA, 5 August 2025; captured from the publisher's page on 13 December 2026)
- [Bagumbaran2025 - Medical mission brings health services to remote Iligan barangays](interoperability/pdf/Bagumbaran2025%20-%20Medical%20mission%20brings%20health%20services%20to%20remote%20Iligan%20barangays.pdf) (PIA, 1 October 2025; captured from the publisher's page on 13 December 2026)
- [Evio2024 - Formative Evaluation of the Implementation of eHealth in the Philippines: A Qualitative Study](interoperability/pdf/Evio2024%20-%20Formative%20Evaluation%20of%20the%20Implementation%20of%20eHealth%20in%20the%20Philippines%20-%20A%20Qualitative%20Study.pdf)
- [Mandl2020 - Push Button Population Health: The SMART-HL7 FHIR Bulk Data Access Application Programming Interface](interoperability/pdf/Mandl2020%20-%20Push%20Button%20Population%20Health%20-%20The%20SMART-HL7%20FHIR%20Bulk%20Data%20Access%20Application%20Programming%20Interface.pdf)
- [PhilHealth2016 - Electronic Medical Record System](interoperability/pdf/PhilHealth2016%20-%20Electronic%20Medical%20Record%20System.pdf)
- [PhilHealth2022 - National Health Data Repository Framework](interoperability/pdf/PhilHealth2022%20-%20National%20Health%20Data%20Repository%20Framework.pdf)
- [PSA2025 - Percentage of Households with Internet Connection Increased to 48.8 percent in 2024](interoperability/pdf/PSA2025%20-%20Percentage%20of%20Households%20with%20Internet%20Connection%20Increased%20to%2048.8%20percent%20in%202024.pdf)
- [RA11223_2019 - Universal Health Care Act](interoperability/pdf/RA11223_2019%20-%20Universal%20Health%20Care%20Act.pdf)
- [Rocha2024 - The Implementation of IClinicSys in Rural Health Units](interoperability/pdf/Rocha2024%20-%20The%20Implementation%20of%20IClinicSys%20in%20Rural%20Health%20Units.pdf)
- [Ulep2021 - Primary Health Care and Management of Noncommunicable Diseases in the Philippines](interoperability/pdf/Ulep2021%20-%20Primary%20Health%20Care%20and%20Management%20of%20Noncommunicable%20Diseases%20in%20the%20Philippines.pdf)
- [Zuniga2026 - Development and implementation of an interoperable local health information exchange platform for the attainment of universal health coverage in the Philippines](interoperability/pdf/Zuniga2026%20-%20Development%20and%20implementation%20of%20an%20interoperable%20local%20health%20information%20exchange%20platform%20for%20the%20attainment%20of%20universal%20health%20coverage%20in%20the%20Philippines.pdf)

## literature/methods

- [Bertsimas2020 - From Predictive to Prescriptive Analytics](literature/methods/pdf/Bertsimas2020%20-%20From%20Predictive%20to%20Prescriptive%20Analytics.pdf)
- [Croston1972 - Forecasting and Stock Control for Intermittent Demands](literature/methods/pdf/Croston1972%20-%20Forecasting%20and%20Stock%20Control%20for%20Intermittent%20Demands.pdf)
- [Elmachtoub2022 - Smart “Predict, then Optimize”](literature/methods/pdf/Elmachtoub2022%20-%20Smart%20%E2%80%9CPredict%2C%20then%20Optimize%E2%80%9D.pdf)
- [Hewamalage2023 - Forecast Evaluation for Data Scientists: Common Pitfalls and Best Practices](literature/methods/pdf/Hewamalage2023%20-%20Forecast%20Evaluation%20for%20Data%20Scientists%20-%20Common%20Pitfalls%20and%20Best%20Practices.pdf)
- [Huber2019 - A data-driven newsvendor problem: From data to decision](literature/methods/pdf/Huber2019%20-%20A%20data-driven%20newsvendor%20problem%20-%20From%20data%20to%20decision.pdf)
- [Hyndman2006 - Another look at measures of forecast accuracy](literature/methods/pdf/Hyndman2006%20-%20Another%20look%20at%20measures%20of%20forecast%20accuracy.pdf)
- [Hyndman2011 - Optimal combination forecasts for hierarchical time series](literature/methods/pdf/Hyndman2011%20-%20Optimal%20combination%20forecasts%20for%20hierarchical%20time%20series.pdf)
- [Hyndman2016 - Fast computation of reconciled forecasts for hierarchical and grouped time series](literature/methods/pdf/Hyndman2016%20-%20Fast%20computation%20of%20reconciled%20forecasts%20for%20hierarchical%20and%20grouped%20time%20series.pdf)
- [Makridakis2022 - M5 accuracy competition: Results, findings, and conclusions](literature/methods/pdf/Makridakis2022%20-%20M5%20accuracy%20competition%20-%20Results%2C%20findings%2C%20and%20conclusions.pdf)
- [Panagiotelis2021 - Forecast reconciliation: A geometric view with new insights on bias correction](literature/methods/pdf/Panagiotelis2021%20-%20Forecast%20reconciliation%20-%20A%20geometric%20view%20with%20new%20insights%20on%20bias%20correction.pdf)
- [Qin2011 - The Newsvendor Problem: Review and Directions for Future Research](literature/methods/pdf/Qin2011%20-%20The%20Newsvendor%20Problem%20-%20Review%20and%20Directions%20for%20Future%20Research.pdf)
- [Quick2015 - Zeros and ones: a case for suppressing zeros in sensitive count data with an application to stroke mortality](literature/methods/pdf/Quick2015%20-%20Zeros%20and%20ones%20-%20a%20case%20for%20suppressing%20zeros%20in%20sensitive%20count%20data%20with%20an%20application%20to%20stroke%20mortality.pdf)
- [Syntetos2005 - On the categorization of demand patterns](literature/methods/pdf/Syntetos2005%20-%20On%20the%20categorization%20of%20demand%20patterns.pdf)
- [Syntetos2005 - The accuracy of intermittent demand estimates](literature/methods/pdf/Syntetos2005%20-%20The%20accuracy%20of%20intermittent%20demand%20estimates.pdf)
- [Teunter2011 - Intermittent demand: Linking forecasting to inventory obsolescence](literature/methods/pdf/Teunter2011%20-%20Intermittent%20demand%20-%20Linking%20forecasting%20to%20inventory%20obsolescence.pdf)
- [Wickramasuriya2019 - Optimal forecast reconciliation for hierarchical and grouped time series through trace minimization](literature/methods/pdf/Wickramasuriya2019%20-%20Optimal%20forecast%20reconciliation%20for%20hierarchical%20and%20grouped%20time%20series%20through%20trace%20minimization.pdf)
- [Willemain2004 - A new approach to forecasting intermittent demand for service parts inventories](literature/methods/pdf/Willemain2004%20-%20A%20new%20approach%20to%20forecasting%20intermittent%20demand%20for%20service%20parts%20inventories.pdf)

## literature

- [Aryani2026 - Determinants, Models, performances, and strategies of supply chain to address medicine stockouts in primary health care: a scoping review](literature/pdf/Aryani2026%20-%20Determinants%2C%20Models%2C%20performances%2C%20and%20strategies%20of%20supply%20chain%20to%20address%20medicine%20stockouts%20in%20primary%20health%20care%20-%20a%20scoping%20review.pdf)
- [Biadigilign2026 - The prediction of essential medicine demand using machine learning and traditional methods on EPSS Gondar hub 2018–2022 data](literature/pdf/Biadigilign2026%20-%20The%20prediction%20of%20essential%20medicine%20demand%20using%20machine%20learning%20and%20traditional%20methods%20on%20EPSS%20Gondar%20hub%202018%E2%80%932022%20data.pdf)
- [Islam2026 - Implementation of a Predictive-Analytics Framework for Pharmaceutical Demand Forecasting and Supply-Chain Resilience in U.S. Healthcare Markets](literature/pdf/Islam2026%20-%20Implementation%20of%20a%20Predictive-Analytics%20Framework%20for%20Pharmaceutical%20Demand%20Forecasting%20and%20Supply-Chain%20Resilience%20in%20U.S.%20Healthcare%20Markets.pdf)
- [Johnson2026 - Triple A: How Analytics, AI, and Algorithms Are Improving Inventory Management in Healthcare](literature/pdf/Johnson2026%20-%20Triple%20A%20-%20How%20Analytics%2C%20AI%2C%20and%20Algorithms%20Are%20Improving%20Inventory%20Management%20in%20Healthcare.pdf)
- [Karimi2021 - Managing Commodity Stock-outs in Public Health Supply Chains in Developing Countries: An Empirical Analysis](literature/pdf/Karimi2021%20-%20Managing%20Commodity%20Stock-outs%20in%20Public%20Health%20Supply%20Chains%20in%20Developing%20Countries%20-%20An%20Empirical%20Analysis.pdf)
- [Lim2022 - Barangay Integrated Management System with Mobile Support](literature/pdf/Lim2022%20-%20Barangay%20Integrated%20Management%20System%20with%20Mobile%20Support.pdf)
- [Liu2026 - Optimising hospital pharmacy inventory for high-value, intermittent-demand drugs using a machine-learning approach with LightGBM-Tweedie regression: a single-centre, retrospective study](literature/pdf/Liu2026%20-%20Optimising%20hospital%20pharmacy%20inventory%20for%20high-value%2C%20intermittent-demand%20drugs%20using%20a%20machine-learning%20approach%20with%20LightGBM-Tweedie%20regression%20-%20a%20single-centre%2C%20retrospective%20study.pdf)
- [Luciano2023 - Medicine Management System: Its Design and Development](literature/pdf/Luciano2023%20-%20Medicine%20Management%20System%20-%20Its%20Design%20and%20Development.pdf)
- [Mousa2023 - Predicting medicine demand using deep learning techniques: A review](literature/pdf/Mousa2023%20-%20Predicting%20medicine%20demand%20using%20deep%20learning%20techniques%20-%20A%20review.pdf)
- [Olaniran2022 - Stock-outs of essential medicines among community health workers (CHWs) in low- and middle-income countries (LMICs): a systematic literature review of the extent, reasons, and consequences](literature/pdf/Olaniran2022%20-%20Stock-outs%20of%20essential%20medicines%20among%20community%20health%20workers%20%28CHWs%29%20in%20low-%20and%20middle-income%20countries%20%28LMICs%29%20-%20a%20systematic%20literature%20review%20of%20the%20extent%2C%20reasons%2C%20and%20consequences.pdf)
- [Pall2023 - Predicting drug shortages using pharmacy data and machine learning](literature/pdf/Pall2023%20-%20Predicting%20drug%20shortages%20using%20pharmacy%20data%20and%20machine%20learning.pdf)
- [Priyadharshini2025 - Optimizing Pharmaceutical Supply Chains using a Hybrid CNN-LSTM Model for Accurate Medicine Demand Forecasting](literature/pdf/Priyadharshini2025%20-%20Optimizing%20Pharmaceutical%20Supply%20Chains%20using%20a%20Hybrid%20CNN-LSTM%20Model%20for%20Accurate%20Medicine%20Demand%20Forecasting.pdf)
- [Ramadhan2026 - Machine Learning Approaches for Pharmaceutical Demand Forecasting: A Bibliometric and Systematic Review of Methods and Research Trends](literature/pdf/Ramadhan2026%20-%20Machine%20Learning%20Approaches%20for%20Pharmaceutical%20Demand%20Forecasting%20-%20A%20Bibliometric%20and%20Systematic%20Review%20of%20Methods%20and%20Research%20Trends.pdf)
- [Roe2026 - Drug shortage in South Korea: machine learning-based prediction models and analysis of duration and causal factors](literature/pdf/Roe2026%20-%20Drug%20shortage%20in%20South%20Korea%20-%20machine%20learning-based%20prediction%20models%20and%20analysis%20of%20duration%20and%20causal%20factors.pdf)
- [Wei2023 - Federated Blood Supply Chain Demand Forecasting: A Case Study](literature/pdf/Wei2023%20-%20Federated%20Blood%20Supply%20Chain%20Demand%20Forecasting%20-%20A%20Case%20Study.pdf)
- [Yanto2023 - Prediction of Drug Demand Based on Deep Learning Approach and Classification Model](literature/pdf/Yanto2023%20-%20Prediction%20of%20Drug%20Demand%20Based%20on%20Deep%20Learning%20Approach%20and%20Classification%20Model.pdf)

## reference

- [csc198-topic-brief](reference/csc198-topic-brief.pdf)
