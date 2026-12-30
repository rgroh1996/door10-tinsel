"""Tests never use the network, never spend tokens and never touch the recorded results."""

import os

os.environ["TINSEL_OFFLINE"] = "1"
