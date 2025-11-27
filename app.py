# app.py
import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from math import exp

st.set_page_config(page_title="Advanced Congestion Control Simulator", layout="wide")
st.title("🔷 Advanced Congestion Control & AQM Simulator")
st.write("Modes: TCP basics, RED, ECN, Token Bucket, Leaky Bucket, PI-AQM, REM. "
         "Pure algorithmic simulation — no datasets, no ML models.")

# ---------------- Sidebar ----------------
st.sidebar.header("Simulation Controls")
mode = st.sidebar.selectbox(
    "Select Mode",
    [
        "TCP Congestion Control",
        "RED Queue Management",
        "ECN Simulation",
        "Token Bucket (Traffic Shaping)",
        "Leaky Bucket (Traffic Policing)",
        "PI Controller AQM",
        "REM (Random Early Marking)"
    ],
)

steps = st.sidebar.slider("Simulation Steps (time ticks)", 50, 1000, 300, step=50)

# Common network params
link_rate_mbps = st.sidebar.slider("Link Rate (Mbps)", 1, 1000, 100)
buffer_size = st.sidebar.slider("Router Buffer Size (packets)", 5, 200, 100)
base_rtt = st.sidebar.slider("Base RTT (ms)", 10, 300, 100)

# Arrival process controls
arrival_lambda = st.sidebar.slider("Mean arrival (pkts/tick)", 1, 50, 8)
burstiness = st.sidebar.slider("Burstiness (0 steady - 1 heavy burst)", 0.0, 1.0, 0.3)

# RED params
red_min_th = st.sidebar.slider("RED Min Threshold (pkts)", 1, buffer_size, 20)
red_max_th = st.sidebar.slider("RED Max Threshold (pkts)", 1, buffer_size, 60)
red_max_p = st.sidebar.slider("RED Max Drop Prob (0-1)", 0.01, 1.0, 0.2)

# Token Bucket params
token_rate = st.sidebar.slider("Token Gen Rate (tokens/tick)", 1, 50, 10)
token_bucket_capacity = st.sidebar.slider("Token Bucket Capacity (tokens)", 1, 500, 100)
packet_size = st.sidebar.slider("Packet size (tokens per pkt)", 1, 10, 1)

# Leaky Bucket params
leaky_out_rate = st.sidebar.slider("Leaky Bucket Out Rate (pkts/tick)", 1, 50, 5)
leaky_bucket_capacity = st.sidebar.slider("Leaky Bucket Capacity (pkts)", 1, 500, 100)

# PI Controller params
pi_q_ref = st.sidebar.slider("PI target queue (q_ref pkts)", 1, buffer_size, 20)
pi_a = st.sidebar.slider("PI proportional gain a", 0.0001, 0.1, 0.002, format="%.4f")
pi_b = st.sidebar.slider("PI integral gain b", 0.0001, 0.1, 0.0005, format="%.4f")
pi_max_p = st.sidebar.slider("PI max drop prob", 0.01, 1.0, 0.5)

# REM params
rem_gamma = st.sidebar.slider("REM gamma (price step)", 0.001, 1.0, 0.05)
rem_input_rate = st.sidebar.slider("REM input target rate (pkts/tick)", 1, 200, 50)

st.sidebar.markdown("---")
st.sidebar.write("Tip: Increase steps to see long-term dynamics.")

# ---------------- Helpers ----------------
def arrival_process(lmbda, burstiness, steps):
    # Poisson with occasional bursts
    arrivals = np.random.poisson(lmbda, size=steps)
    # occasional bursts
    bursts = (np.random.rand(steps) < burstiness * 0.05).astype(int)
    arrivals = arrivals + bursts * np.random.randint(5, 20, size=steps)
    return arrivals

# ---------------- Simulators ----------------

def simulate_tcp_basic(steps):
    cwnd = 1
    ssthresh = 64
    cwnd_hist = []
    events = []
    for t in range(steps):
        # simplistic step per tick: send cwnd, then react
        if cwnd < ssthresh:
            cwnd = cwnd * 2  # slow start (exponential)
            events.append("SlowStart")
        else:
            cwnd = cwnd + 1  # additive increase
            events.append("AIMD")

        # random loss
        if np.random.rand() < 0.04:
            ssthresh = max(2, cwnd // 2)
            cwnd = max(1, ssthresh)
            events[-1] = "Loss -> Fast Retransmit/Recovery"

        cwnd_hist.append(cwnd)
    return cwnd_hist, events

def simulate_red(steps):
    q = 0
    q_hist = []
    drops = []
    avg = 0.0
    w = 0.002  # EWMA weight for avg queue
    for t in range(steps):
        arr = arrival_process(arrival_lambda, burstiness, 1)[0]
        # depart
        dept = min(q, int(link_rate_mbps / 10))  # scaled depart
        q = max(0, q + arr - dept)
        avg = (1 - w) * avg + w * q
        # RED probability based on avg queue
        if avg <= red_min_th:
            pb = 0.0
        elif avg >= red_max_th:
            pb = 1.0
        else:
            pb = red_max_p * (avg - red_min_th) / (red_max_th - red_min_th)
        drop = np.random.rand() < pb
        if drop and q > 0:
            q = max(0, q - 1)
        q_hist.append(q)
        drops.append(int(drop))
    return q_hist, drops

def simulate_ecn(steps):
    cwnd = 10
    cwnd_hist = []
    marks = []
    for t in range(steps):
        arr = arrival_process(arrival_lambda, burstiness, 1)[0]
        q = min(buffer_size, arr)  # toy mapping
        mark = q > (0.7 * buffer_size)
        if mark:
            cwnd = max(1, cwnd - 1)
        else:
            cwnd = cwnd + 1
        cwnd_hist.append(cwnd)
        marks.append(int(mark))
    return cwnd_hist, marks

def simulate_token_bucket(steps):
    tokens = token_bucket_capacity
    allowed = []
    dropped = []
    queue = 0
    queue_hist = []
    for t in range(steps):
        # tokens refill
        tokens = min(token_bucket_capacity, tokens + token_rate)
        arr = arrival_process(arrival_lambda, burstiness, 1)[0]
        # for each arriving packet, check tokens
        a_allowed = 0
        a_dropped = 0
        for _ in range(arr):
            if tokens >= packet_size:
                tokens -= packet_size
                a_allowed += 1
            else:
                a_dropped += 1
        # packets that are allowed now go to queue (link) -> depart
        queue += a_allowed
        depart = min(queue, int(link_rate_mbps / 10))
        queue = max(0, queue - depart)
        queue = min(queue, buffer_size)  # buffer cap
        allowed.append(a_allowed)
        dropped.append(a_dropped)
        queue_hist.append(queue)
    return allowed, dropped, queue_hist

def simulate_leaky_bucket(steps):
    bucket = 0
    accepted = []
    dropped = []
    queue_hist = []
    for t in range(steps):
        arr = arrival_process(arrival_lambda, burstiness, 1)[0]
        # accept up to capacity
        can_accept = min(leaky_bucket_capacity - bucket, arr)
        bucket += can_accept
        dropped.append(arr - can_accept)
        # leak (departure)
        depart = min(bucket, leaky_out_rate)
        bucket = max(0, bucket - depart)
        # the depart goes onto link/queue (we can model subsequent queue if needed)
        queue_hist.append(bucket)
        accepted.append(can_accept)
    return accepted, dropped, queue_hist

def simulate_pi_aqm(steps):
    q = 0
    q_hist = []
    drops = []
    p = 0.0  # drop prob
    for t in range(steps):
        arr = arrival_process(arrival_lambda, burstiness, 1)[0]
        # departures
        dept = min(q, int(link_rate_mbps / 10))
        q = max(0, q + arr - dept)
        # PI controller update (discrete)
        # p(t) = p(t-1) + a*(q - q_ref) + b*(q - q_prev)
        q_prev = q_hist[-1] if q_hist else q
        dp = pi_a * (q - pi_q_ref) + pi_b * (q - q_prev)
        p = max(0.0, min(pi_max_p, p + dp))
        # drop according to p
        drop = 0
        if np.random.rand() < p and q > 0:
            q -= 1
            drop = 1
        q = min(q, buffer_size)
        q_hist.append(q)
        drops.append(drop)
    return q_hist, drops, p

def simulate_rem(steps):
    q = 0
    q_hist = []
    prices = []
    drops = []
    price = 0.0
    service_rate = max(1, int(link_rate_mbps / 10))
    for t in range(steps):
        arr = arrival_process(arrival_lambda, burstiness, 1)[0]
        # simple model: input_rate = arr, output_rate = service_rate if q>0 else arr if small
        input_rate = arr
        output_rate = service_rate
        # price update: price += gamma * (input_rate - output_rate)
        price = max(0.0, price + rem_gamma * (input_rate - output_rate))
        # drop prob from price
        pd = 1.0 - exp(-price)
        # apply marking/dropping
        drop_count = 0
        for _ in range(arr):
            if np.random.rand() < pd:
                drop_count += 1
            else:
                q += 1
        # depart
        dept = min(q, output_rate)
        q = max(0, q - dept)
        q = min(q, buffer_size)
        q_hist.append(q)
        prices.append(price)
        drops.append(drop_count)
    return q_hist, prices, drops

# ---------------- Run Selected Mode ----------------
st.subheader(f"Mode: {mode}")

if mode == "TCP Congestion Control":
    cwnd, events = simulate_tcp_basic(steps)
    fig, ax = plt.subplots()
    ax.plot(cwnd, label="CWND")
    ax.set_xlabel("Time")
    ax.set_ylabel("Congestion Window (pkts)")
    ax.grid(True)
    st.pyplot(fig)
    st.write("Event sample (first 10):", events[:10])

elif mode == "RED Queue Management":
    q_hist, drops = simulate_red(steps)
    fig, ax = plt.subplots()
    ax.plot(q_hist, label="Queue")
    ax.set_xlabel("Time")
    ax.set_ylabel("Queue (pkts)")
    ax.grid(True)
    st.pyplot(fig)
    fig2, ax2 = plt.subplots()
    ax2.plot(drops, label="Drops")
    ax2.set_xlabel("Time")
    ax2.set_ylabel("Drop (1/0)")
    st.pyplot(fig2)

elif mode == "ECN Simulation":
    cwnd, marks = simulate_ecn(steps)
    fig, ax = plt.subplots()
    ax.plot(cwnd)
    ax.set_xlabel("Time")
    ax.set_ylabel("CWND")
    st.pyplot(fig)
    fig2, ax2 = plt.subplots()
    ax2.plot(marks)
    ax2.set_xlabel("Time")
    ax2.set_ylabel("ECN Mark (1/0)")
    st.pyplot(fig2)

elif mode == "Token Bucket (Traffic Shaping)":
    allowed, dropped, q_hist = simulate_token_bucket(steps)
    fig, ax = plt.subplots()
    ax.plot(allowed, label="Allowed")
    ax.plot(dropped, label="Dropped")
    ax.set_xlabel("Time")
    ax.set_ylabel("Packets")
    ax.legend()
    ax.grid(True)
    st.pyplot(fig)
    fig2, ax2 = plt.subplots()
    ax2.plot(q_hist)
    ax2.set_xlabel("Time")
    ax2.set_ylabel("Queue (pkts)")
    st.pyplot(fig2)
    st.write(f"Token rate: {token_rate}/tick, bucket capacity: {token_bucket_capacity}, pkt size: {packet_size}")

elif mode == "Leaky Bucket (Traffic Policing)":
    accepted, dropped, q_hist = simulate_leaky_bucket(steps)
    fig, ax = plt.subplots()
    ax.plot(accepted, label="Accepted")
    ax.plot(dropped, label="Dropped")
    ax.set_xlabel("Time")
    ax.set_ylabel("Packets")
    ax.legend()
    ax.grid(True)
    st.pyplot(fig)
    fig2, ax2 = plt.subplots()
    ax2.plot(q_hist)
    ax2.set_xlabel("Time")
    ax2.set_ylabel("Bucket Occupancy")
    st.pyplot(fig2)
    st.write(f"Leaky out rate: {leaky_out_rate}/tick, capacity: {leaky_bucket_capacity}")

elif mode == "PI Controller AQM":
    q_hist, drops, last_p = simulate_pi_aqm(steps)
    fig, ax = plt.subplots()
    ax.plot(q_hist, label="Queue")
    ax.set_xlabel("Time")
    ax.set_ylabel("Queue (pkts)")
    ax.grid(True)
    st.pyplot(fig)
    fig2, ax2 = plt.subplots()
    ax2.plot(drops, label="Drops")
    ax2.set_xlabel("Time")
    ax2.set_ylabel("Drop (1/0)")
    st.pyplot(fig2)
    st.write(f"Final PI drop probability (p): {last_p:.4f}")
    st.write("PI parameters: a (prop)=", pi_a, ", b (int)=", pi_b, ", q_ref=", pi_q_ref)

elif mode == "REM (Random Early Marking)":
    q_hist, prices, drops = simulate_rem(steps)
    fig, ax = plt.subplots()
    ax.plot(q_hist, label="Queue")
    ax.set_xlabel("Time")
    ax.set_ylabel("Queue (pkts)")
    ax.grid(True)
    st.pyplot(fig)
    fig2, ax2 = plt.subplots()
    ax2.plot(prices, label="Price")
    ax2.set_xlabel("Time")
    ax2.set_ylabel("Price")
    st.pyplot(fig2)
    fig3, ax3 = plt.subplots()
    ax3.plot(drops, label="Dropped pkts")
    ax3.set_xlabel("Time")
    ax3.set_ylabel("Dropped")
    st.pyplot(fig3)
    st.write(f"REM gamma: {rem_gamma}, input target rate: {rem_input_rate}/tick")

# ---------------- Footer / Help ----------------
st.markdown("---")
st.write("📘 Notes:")
st.write("- All simulations are simplified algorithmic models for educational/demo purposes.")
