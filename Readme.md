<!-- Pseudo-Code -->
<!-- initialize Q-network and target network
replay_buffer = []
for episode in episodes:
    state = env.reset(random_position_by_curriculum)
    done = False
    while not done:
        legal = env.legal_mask(state)
        if random() < epsilon:
            action = random_legal()
        else:
            q_values = Q(state)
            action = argmax(q_values with mask)
        next_state, reward, done, info = env.step(action)
        store transition in replay_buffer
        sample minibatch and update Q-network
        periodically update target network
    anneal epsilon -->

