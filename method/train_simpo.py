#!/usr/bin/env python3
"""SimPO variant (paper Table 3, diagnostic only): reference-free preference optimization.

Same data and assistant as train_dpo.py; see that file for the options.
"""

from train_dpo import main

if __name__ == "__main__":
    main(default_loss="simpo")
