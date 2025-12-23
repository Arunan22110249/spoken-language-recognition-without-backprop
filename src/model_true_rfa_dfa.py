
import torch, torch.nn as nn
import config
class Base(nn.Module):
    def __init__(self):
        super().__init__()
        self.W1=nn.Parameter(torch.randn(config.H1,config.N_MELS)*0.1,False)
        self.W2=nn.Parameter(torch.randn(config.H2,config.H1)*0.1,False)
        self.W3=nn.Parameter(torch.randn(config.H3,config.H2)*0.1,False)
        self.W4=nn.Parameter(torch.randn(config.NUM_CLASSES,config.H3)*0.1,False)
        self.relu=nn.ReLU()
    def forward(self,x):
        a1=self.W1@x; h1=self.relu(a1)
        a2=self.W2@h1; h2=self.relu(a2)
        a3=self.W3@h2; h3=self.relu(a3)
        y=torch.softmax(self.W4@h3,dim=0)
        return y,(x,a1,h1,a2,h2,a3,h3)
class RFA(Base):
    def __init__(self):
        super().__init__()
        self.B3=nn.Parameter(torch.randn(config.H3,config.NUM_CLASSES)*0.1,False)
        self.B2=nn.Parameter(torch.randn(config.H2,config.H3)*0.1,False)
        self.B1=nn.Parameter(torch.randn(config.H1,config.H2)*0.1,False)
    def train_step(self,x,t):
        y,(x,a1,h1,a2,h2,a3,h3)=self.forward(x)
        target=torch.zeros(config.NUM_CLASSES); target[t]=1
        d4=y-target
        d3=(self.B3@d4)*(a3>0)
        d2=(self.B2@d3)*(a2>0)
        d1=(self.B1@d2)*(a1>0)
        lr=config.LR
        self.W4.data-=lr*d4.view(-1,1)@h3.view(1,-1)
        self.W3.data-=lr*d3.view(-1,1)@h2.view(1,-1)
        self.W2.data-=lr*d2.view(-1,1)@h1.view(1,-1)
        self.W1.data-=lr*d1.view(-1,1)@x.view(1,-1)
class DFA(Base):
    def __init__(self):
        super().__init__()
        self.B3=nn.Parameter(torch.randn(config.H3,config.NUM_CLASSES)*0.1,False)
        self.B2=nn.Parameter(torch.randn(config.H2,config.NUM_CLASSES)*0.1,False)
        self.B1=nn.Parameter(torch.randn(config.H1,config.NUM_CLASSES)*0.1,False)
    def train_step(self,x,t):
        y,(x,a1,h1,a2,h2,a3,h3)=self.forward(x)
        target=torch.zeros(config.NUM_CLASSES); target[t]=1
        d4=y-target
        d3=(self.B3@d4)*(a3>0)
        d2=(self.B2@d4)*(a2>0)
        d1=(self.B1@d4)*(a1>0)
        lr=config.LR
        self.W4.data-=lr*d4.view(-1,1)@h3.view(1,-1)
        self.W3.data-=lr*d3.view(-1,1)@h2.view(1,-1)
        self.W2.data-=lr*d2.view(-1,1)@h1.view(1,-1)
        self.W1.data-=lr*d1.view(-1,1)@x.view(1,-1)
