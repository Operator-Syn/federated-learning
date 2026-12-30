# Statements about the mechanisms, checked against their papers

**In short:** Chapter 2 and sections 3.2 and 3.4 describe the nine mechanisms mostly right. One sentence is wrong, seven should be more exact, and five are small wording points. None changes which three mechanisms are compared. The last part holds draft text for the results of the review.

**State:** a list for Yash. Nothing in the thesis was changed. The review itself is in [mechanism_review.md](../mechanism_review.md).

**Checked:** the thesis document as of December 28, 2026, sections 2.3 to 2.5, Table 2.1, the selection sentences of 1.1, 3.1, 3.2, 3.4.3 to 3.4.6 and the mechanism sentences of 3.4.10 and 3.5, against the PDFs in `docs/federated-learning/`. Page numbers are those printed on the pages. Every paper here is reviewed in the group's Zotero library, with highlights and a note.

## Wrong

| Where | The thesis says | The paper says | Possible fix |
|---|---|---|---|
| 2.3, on FedBalancer | Its gain "is measured in completed clients per unit of time" | That measure, called deadline efficiency, only picks the deadline of a round (Shin et al., p. 6). The gain is reported as time to accuracy, 1.20 to 4.48 times faster, and as accuracy (p. 1 and 9). Section 2.5 has it right, so the two sections disagree. | "FedBalancer's gain, by contrast, is measured in time to accuracy, which is an efficiency objective" |

## Should be more exact

| Where | The thesis says | The paper says | Possible fix |
|---|---|---|---|
| 3.4.3, on all three | Model updates are combined "with the mechanism's own weighting" | RBCS-F has none. The text says only that the server aggregates the models, and Fig 1 shows a plain mean in which every client counts the same (T. Huang et al., 2021, p. 3). | Add: "RBCS-F gives no weights of its own, so the sample-weighted average of Equation 3.6 is used with it" |
| 3.2 and 3.4.3, on E3CS | The global model replaces "a failed model update" | It stands in for every client that failed and for every client that was not selected, with weights over the data of all clients (T. Huang et al., 2022, Eq 5, p. 6). One round then moves the model much less than a round of the baseline. | "uses the current global model in place of every client that was not selected or failed" |
| 3.2, on E3CS | It is listed under availability-aware selection | It learns which clients fail and does not see who is available before it draws (p. 6 and 8). Section 2.5 and Table 2.1 put it under fairness-aware selection. | List it with the fairness-aware studies in 3.2 as well |
| 3.4.3, on F3AST | A station that is rarely reachable "still counts", because its updates "are given more weight when they do arrive" | That holds once the station is selected. F3AST picks by data share divided by rate (Ribero et al., Eq 3 and 4, p. 4 to 5), so a station with few records is picked rarely. Here the stations that are rarely online also have the fewest records. In a simulation with the real numbers of rows, eight of them stayed below a rate of 0.10 without a floor, and two or three were never selected in 150 rounds. | Add: "This helps a station only when it is selected. Because F3AST favors stations with more records, the participation floor is needed for stations with few" |
| 3.4.6, on F3AST | A fixed K, a run of T rounds and a starting rate "are not part of it as published" | The algorithm takes T as an input and starts from any rate (Algorithm 1, p. 5). A fixed K is named as a special case (p. 4) and used in the experiments, with K = 10 (p. 8). | "sets three things that the paper leaves open" |
| 3.4.4, after Eq 3.8 | H(r) "denotes the selection variance" | H(r) bounds the variance that selection adds. It is not the variance itself (p. 5). The highlight in Zotero says the same. | "denotes the bound on the selection variance" |
| 3.2, on Power-of-Choice | Left out because it favors high loss and sets no minimum | Right (Cho et al., p. 5). A panel may ask about availability: the paper handles it by drawing only from the available clients (p. 6 and Appendix G.3, p. 21 to 22). | Add: "although it can be limited to available clients" |

## Small wording points

| Where | The thesis says | The paper says | Possible fix |
|---|---|---|---|
| 2.3, on FedBalancer | "the spread between clients reaches up to 12 times the round completion time" | The round completion time differs by up to 12 times between clients. The paper takes this number from another work (its reference 43) (p. 2). | "round completion times differ by up to 12 times between clients" |
| 2.5, on Power-of-Choice | Accuracy improvements "of up to 10%" | "10% higher" (p. 1) and "at least 10%" in one experiment (p. 7) | "of about 10%" |
| 2.5, on FairFedCS | Both gains are "compared with the best-performing alternative" | Two different ones: RBCS-F for the 19.6% in fairness, RBFF for the 0.73% in accuracy (p. 5) | "compared with the best alternative on each measure" |
| 2.5, on E3CS | It reaches a target accuracy up to two times faster "than the compared methods" | So the abstract says (p. 1). In its tables FedCS, which always picks the most reliable clients, is faster at the lower targets and then ends with the lowest accuracy (Table II, p. 13; Table III, p. 14). | "than random selection", or keep it and name the abstract's wording |
| 1.1, on existing mechanisms | Cho et al. (2020) is cited among the "fairness-aware and availability-aware" strategies | Power-of-Choice picks clients by their loss (p. 5). Its analysis shows the bias that this causes. | Leave Cho et al. out of that citation, or add "loss-based" |

## Checked and right

- **F3AST's averaging, Eq 3.11:** the thesis divides by the rate from before the round's update. So does the text of the paper (Eq 5 and the sentences below it, p. 5), while its Algorithm 1 divides by the updated rate (lines 5 and 9, p. 5). Both are published, so nothing has to change. A panel may ask about it.
- **F3AST:** unknown availability (p. 2), choice among available clients (p. 5), weights by participation rate (p. 5), no minimum per client, rate step of the order 1/T (p. 5), simulated availability (p. 8), benchmark data (p. 7).
- **RBCS-F:** choice among available clients, long-term rate, virtual queues and the soft constraint (p. 4), learned exchange time (p. 6 to 7), rate of 0.15 with 8 of 40 clients (p. 9).
- **E3CS:** clients that may fail (p. 1 and 6), minimum chance (p. 7), a minimum of 0.10 with 20 of 100 clients, which is its version E3CS-0.5 (p. 11 and 12).
- **MIFA, FedBuff, ColRel:** none chooses the clients of a synchronous round (Gu et al., p. 4 to 5; Nguyen et al., p. 4; Yemini et al., p. 9). The limits named in 2.4 are in the papers: old updates, bounded staleness (Nguyen et al., p. 5), equal data distributions (Yemini et al., p. 11).
- **FedBuff's numbers:** 3.3 and 2.5 times (p. 1), counted in client trips (p. 6).
- **FairFedCS:** nothing in the paper on clients that are offline or fail.
- **FedBalancer:** 1.20 to 4.48 times and 1.1% to 5.0% (p. 1).

**Yemini et al.:** the thesis cites the 2024 journal version, while the PDF with the highlights is the 2022 preprint. The page numbers here are those of the preprint. The statements should be looked up once in the journal version before the final print.

## Draft text for the results of the review

For the chapter that reports the choice (3.2 leaves it to the results). Since December 29 the choice is made by Experiment 2, which runs all three, so the last sentence is in brackets until its results are in. Text on how it chooses is in [experiment-2-three-mechanisms.md](experiment-2-three-mechanisms.md).

> The three mechanisms were checked against the five criteria using their original papers. All three choose the clients of a synchronous round and can run with 47 stations, so the first and fourth criteria do not separate them. F3AST and RBCS-F choose only among the stations that are available, while E3CS draws first and learns from failures. RBCS-F meets the third criterion most directly because it guarantees each client a long-term rate. E3CS sets a minimum probability, and F3AST only tracks how often each client takes part. For the fifth criterion, F3AST and E3CS come with their own weights, and RBCS-F needs the sample-weighted average of FedAvg.
>
> The criteria leave F3AST and RBCS-F close together. A simulation of the selection alone, with the training rows and the availability of the 47 stations under scenario S2, shows where they differ. With 10 stations per round and a participation floor of 0.10, every station reaches the floor under both. F3AST selects in proportion to a station's share of the data. The stations that are rarely online also have the fewest records, so the low tier takes part in 0.12 of the rounds, against 0.21 under RBCS-F. RBCS-F takes the time of each station into account. This makes its rounds about 40% shorter, but the 12 fastest stations take part in 0.34 of the rounds and the 12 slowest in 0.14. Over all stations participation is therefore more even under F3AST (Jain's index of 0.90 against 0.85). F3AST also leaves fewer settings to choose and corrects the averaging for how often a station takes part. Both are meant for long training. With 150 rounds and a rate step of 1/150, about 37% of F3AST's starting rate is still in the estimate at the end. [Because the criteria do not decide, Experiment 2 ran all three, and its best configuration went into Experiment 3: which one, and with what scores.]

The 37% comes from this block, for the text or a footnote:

```
(1 - 1/T)^T = (149/150)^150 = 0.367
```

Each round keeps 149 of 150 parts of the old rate. Multiplying 0.9933 by itself 150 times leaves 0.367, or about 37%.

## Sources

Only the nine papers of the review, all cited in the thesis already. Jain's index in the draft text can cite Shi et al. (2023, Eq 15, p. 5), who use it on participation divided by data quality. The numbers from the simulation are this study's own.
