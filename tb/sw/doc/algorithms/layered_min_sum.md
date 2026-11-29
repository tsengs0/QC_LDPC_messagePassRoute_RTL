The row-chunk-wise message-passing procedure is summarised in the algorithm below:

| Step | Operation |
|:---:|-----------|
| 1 | Receive the row-chunk-wise V2C messages $Q_{c,i,j}$ from the variable-node processing units. |
| 2 | Compute the stride-unit index $I^{strd}_{c,i,j}$, relative row-chunk index $I^{rrc}_{c,i,j}$, and word address $w(c,i,j)$ according to (1) and (2). |
| 3 | Generate the L1BS cyclic-shift amount $\hat{S}^{(1)}_{c,i,j}$ according to (4). |
| 4 | Apply the L1BS barrel shifter to perform the required cyclic permutation of the row chunk. |
| 5 | Store the permuted row chunk in the message-pass buffer instance indexed by $I^{rrc}_{c,i,j}$, using page address $I^{strd}_{c,i,j}$ and word address $w(c,i+1,j)$. |
| 6 | Generate the message-pass-buffer read address $\hat{A}^{(2)}$ and the L2BS multiplexer-selection signal $\hat{S}^{(2)}$ according to (6). |
| 7 | Retrieve the permuted row chunk from the corresponding message-pass buffer. |
| 8 | Apply the L2BS multiplexing operation to restore the required row-chunk ordering. |
| 9 | Forward the aligned row chunk to the corresponding check-node processing unit. |

---

**Algorithm 1. Classical Layered Min-Sum Decoding for a QC-LDPC Code**

| Step | Operation |
|:---:|-----------|
| 1 | Initialize all check-to-variable messages $R_{m,n}=0$. |
| 2 | Set iteration counter $i \leftarrow 0$. |
| 3 | Compute the channel LLRs $L_n^{\mathrm{ch}}$ for all variable nodes $n$. |
| 4 | Initialize the variable-node beliefs $L_n \leftarrow L_n^{\mathrm{ch}}$. |
| 5 | **while** $i < I_{\max}$ and parity check is not satisfied **do** |
| 6 | &emsp; **for each layer** $l=0,\ldots,M_b-1$ **do** |
| 7 | &emsp;&emsp; Identify all non-zero submatrices $H_b(l,b)$ in the current layer. |
| 8 | &emsp;&emsp; **for each connected block column** $b$ **do** |
| 9 | &emsp;&emsp;&emsp; Perform cyclic permutation according to shift value $s_{l,b}$. |
| 10 | &emsp;&emsp;&emsp; Compute the variable-to-check messages |
|    | &emsp;&emsp;&emsp; $Q_{l,b,z}=L_{b,z}-R_{l,b,z}$. |
| 11 | &emsp;&emsp; **end for** |
| 12 | &emsp;&emsp; Determine the sign product |
|    | &emsp;&emsp; $\Pi=\prod \operatorname{sgn}(Q_{l,b,z})$. |
| 13 | &emsp;&emsp; Determine the first and second minima |
|    | &emsp;&emsp; $m_1=\min |Q_{l,b,z}|$, $m_2=\min_2 |Q_{l,b,z}|$. |
| 14 | &emsp;&emsp; **for each connected block column** $b$ **do** |
| 15 | &emsp;&emsp;&emsp; Generate the check-to-variable messages |
|    | &emsp;&emsp;&emsp; $R_{l,b,z}^{\mathrm{new}}=\Pi\,\operatorname{sgn}(Q_{l,b,z}) \times (m_2 \text{ if } |Q_{l,b,z}|=m_1 \text{ else } m_1)$. |
| 16 | &emsp;&emsp;&emsp; Update the variable-node beliefs |
|    | &emsp;&emsp;&emsp; $L_{b,z}\leftarrow Q_{l,b,z}+R_{l,b,z}^{\mathrm{new}}$. |
| 17 | &emsp;&emsp;&emsp; Perform inverse cyclic permutation and store $R_{l,b,z}^{\mathrm{new}}$. |
| 18 | &emsp;&emsp; **end for** |
| 19 | &emsp; **end for** |
| 20 | &emsp; $i \leftarrow i+1$. |
| 21 | **end while** |
| 22 | Output the hard decisions $\hat{x}_n=(L_n<0)$. |