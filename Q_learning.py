import numpy as np 
import random 
# number of states (rooms) and actions(left,right)
states=6
actions=2  
# 0 =left 1 = right
#  reward table(goal = state 5)
rewards = np.array([0,0,0,0,0,10])
# initialize Q - table with zeros 
Q = np.zeros((states,actions))
# parameters 
alpha = 0.1    #learning rate 
gamma=0.9     #discount factor  
epsilon =0.2   #chance of random move (exploration)
episode =1000

# Q-learning
for _ in range(episode):
    state = 0 #start at room 0 

    while state !=5:
        # choose action (explore or exploit)
        if random.uniform(0,1)<epsilon:
            action = random.randint(0, actions -1)
        else:
            action = np.argmax(Q[state]) #exploit best action so far  
    

    # take  action
        if action ==1:
           next_state = min (state+1,5)
        else:
          next_state = max(state -1,0)

        # reward 
        reward =rewards[next_state]

        # Q - learning update  
        Q[state,action]= Q[state,action]+alpha *(
            reward + gamma *np.max(Q[next_state])-Q[state,action]
        )

        state =next_state

print('learning Q-table')
print(Q)

# test the policy 
print('/n best path from start to goal:')
state= 0 
while state!=5:
    action=np.argmax(Q[state])
    if action == 1:
        state +=1
        print('move  right ',state)
    else:
        state-=1
        print('move left ',state)
