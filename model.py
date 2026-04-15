import torch 
import math
from torch import nn
import torch.nn.functional as F

class PositionalEncoder(nn.Module):
    def __init__(self,d_model,max_len=10000):
        super(PositionalEncoder,self).__init__()
        self.d_model=d_model
        encodings=torch.zeros(max_len,d_model)
        pos=torch.arange(0,max_len,dtype=torch.float)
        inv_freq=1/(10000**(torch.arange(0.0,d_model,2.0)/d_model))
        encodings[:,0::2]=torch.sin(pos[:,None]*inv_freq)
        encodings[:,1::2]=torch.cos(pos[:,None]*inv_freq)
        self.register_buffer('encodings',encodings)
    def forward(self,len):
        return self.encodings[:len,:]

class RelativeMultiHeadAttention(nn.Module):
    def __init__(self,d_model=144,num_heads=4,dropout=0.1,positional_encoder=PositionalEncoder(144)):
        super(RelativeMultiHeadAttention,self).__init__()
        assert d_model%num_heads==0
        self.d_model=d_model
        self.d_head=d_model//num_heads
        self.num_heads=num_heads
        self.W_q=nn.Linear(d_model,d_model)
        self.W_k=nn.Linear(d_model,d_model)
        self.W_v=nn.Linear(d_model,d_model)
        self.W_pos=nn.Linear(d_model,d_model,bias=False)
        self.W_out=nn.Linear(d_model,d_model)
        self.u=nn.Parameter(torch.Tensor(self.num_heads,self.d_head))
        self.v=nn.Parameter(torch.Tensor(self.num_heads,self.d_head))
        torch.nn.init.xavier_uniform_(self.u)
        torch.nn.init.xavier_uniform_(self.v)
        self.layer_norm=nn.LayerNorm(d_model,eps=6.1e-5)
        self.positional_encoder=positional_encoder
        self.dropout=nn.Dropout(dropout)
    def forward(self,x,mask=None):
        batch_size,seq_length,_=x.size()
        x=self.layer_norm(x)
        pos_emb=self.positional_encoder(seq_length)
        pos_emb=pos_emb.repeat(batch_size,1,1)
        q=self.W_q(x).view(batch_size,seq_length,self.num_heads,self.d_head)
        k=self.W_k(x).view(batch_size,seq_length,self.num_heads,self.d_head).permute(0,2,3,1)
        v=self.W_v(x).view(batch_size,seq_length,self.num_heads,self.d_head).permute(0,2,3,1)
        pos_emb=self.W_pos(pos_emb).view(batch_size,-1,self.num_heads,self.d_head).permute(0,2,3,1)
        AC=torch.matmul((q+self.u).transpose(1,2),k)
        BD=torch.matmul((q+self.v).transpose(1,2),pos_emb)
        BD=self.rel_shift(BD)
        attn=(AC+BD)/math.sqrt(self.d_model)
        if mask is not None:
            mask=mask.unsqueeze(1)
            mask_value=-1e+30 if attn.dtype==torch.float32 else -1e+4
            attn.masked_fill(mask,mask_value)
        attn=F.softmax(attn,-1)
        output=torch.matmul(attn,v.transpose(2,3)).transpose(1,2)
        output=output.contiguous().view(batch_size,-1,self.d_model)
        output=self.W_out(output)
        return self.dropout(output)

    def rel_shift(self,emb):
        batch_size,num_heads,seq_length1,seq_length2=emb.size()
        zeros=emb.new_zeros(batch_size,num_heads,seq_length1,1)
        padded_emb=torch.cat([zeros,emb],dim=-1)
        padded_emb=padded_emb.view(batch_size,num_heads,seq_length2+1,seq_length1)
        shifted_emb=padded_emb[:,:,1:].view_as(emb)
        return shifted_emb
    
class ConvBlock(nn.Module):
    def __init__(self,d_model=144,kernel_size=31,dropout=0.1):
        super(ConvBlock,self).__init__()
        self.layer_norm=nn.LayerNorm(d_model,eps=6.1e-5)
        kernel_size=31
        self.module=nn.Sequential(
            nn.Conv1d(in_channels=d_model,out_channels=d_model*2,kernel_size=1),
            nn.GLU(dim=1),
            nn.Conv1d(in_channels=d_model,out_channels=d_model,kernel_size=kernel_size,padding='same',groups=d_model),
            nn.BatchNorm1d(d_model,eps=6.1e-5),
            nn.SiLU(),
            nn.Conv1d(in_channels=d_model,out_channels=d_model,kernel_size=1),
            nn.Dropout(dropout)
        )
    def forward(self,x):
        x=self.layer_norm(x)
        x=x.transpose(1,2)
        x=self.module(x)
        return x.transpose(1,2)

class FeedForwardBlock(nn.Module):
    def __init__(self,d_model=144,expansion=4,dropout=0.1):
        super(FeedForwardBlock,self).__init__()
        self.module=nn.Sequential(
            nn.LayerNorm(d_model,eps=6.1e-5),
            nn.Linear(d_model,d_model*expansion),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model*expansion,d_model),
            nn.Dropout(dropout)
        )
    def forward(self,x):
        return self.module(x)

class Conv2dSubsampling(nn.Module):
    def __init__(self,d_model=144):
        super(Conv2dSubsampling,self).__init__()
        self.module=nn.Sequential(
            nn.Conv2d(in_channels=1,out_channels=d_model,kernel_size=3,stride=2),
            nn.ReLU(),
            nn.Conv2d(in_channels=d_model,out_channels=d_model,kernel_size=3,stride=2),
            nn.ReLU(),
        )
    def forward(self,x):
        output=self.module(x.unsqueeze(1))
        batch_size,d_model,subsampled_time,subsampled_freq=output.size()
        output=output.permute(0,2,1,3)
        output=output.contiguous().view(batch_size,subsampled_time,d_model*subsampled_freq)
        return output

class ConformerBlock(nn.Module):
    def __init__(
        self,
        d_model=144,
        conv_kernel_size=31,
        feed_forward_residual_factor=.5,
        feed_forward_expansion_factor=4,
        num_heads=4,
        positional_encoder=PositionalEncoder(144),
        dropout=0.1,
    ):
        super(ConformerBlock,self).__init__()
        self.residual_factor=feed_forward_residual_factor
        self.ff1=FeedForwardBlock(d_model,feed_forward_expansion_factor,dropout)
        self.attention=RelativeMultiHeadAttention(d_model,num_heads,dropout,positional_encoder)
        self.conv_block=ConvBlock(d_model,conv_kernel_size,dropout)
        self.ff2=FeedForwardBlock(d_model,feed_forward_expansion_factor,dropout)
        self.layer_norm=nn.LayerNorm(d_model,eps=6.1e-5)
    def forward(self,x,mask=None):
        x=x+(self.residual_factor*self.ff1(x))
        x=x+self.attention(x,mask=mask)
        x=x+self.conv_block(x)
        x=x+(self.residual_factor*self.ff2(x))
        x=self.layer_norm(x)
        return x

class ConformerEncoder(nn.Module):
    def __init__(
        self,
        d_input=80,
        d_model=144,
        num_layers=16,
        conv_kernel_size=31,
        feed_forward_residual_factor=.5,
        feed_forward_expansion_factor=4,
        num_heads=4,
        dropout=0.1,
    ):
        super(ConformerEncoder,self).__init__()
        self.conv_subsample=Conv2dSubsampling(d_model=d_model)
        self.linear_proj=nn.Linear(d_model*(((d_input-1)//2-1)//2),d_model)
        self.dropout=nn.Dropout(p=dropout)
        positional_encoder=PositionalEncoder(d_model)
        self.layers=nn.ModuleList([ConformerBlock(
            d_model=d_model,
            conv_kernel_size=conv_kernel_size,
            feed_forward_residual_factor=feed_forward_residual_factor,
            feed_forward_expansion_factor=feed_forward_expansion_factor,
            num_heads=num_heads,
            positional_encoder=positional_encoder,
            dropout=dropout,
        ) for _ in range(num_layers)])
    def forward(self,x,mask=None):
        x=self.conv_subsample(x)
        if mask is not None:
            mask=mask[:,:-2:2,:-2:2]
            mask=mask[:,:-2:2,:-2:2]
            assert mask.shape[1]==x.shape[1], f'{mask.shape} {x.shape}'
        x=self.linear_proj(x)
        x=self.dropout(x)
        for layer in self.layers:
            x=layer(x,mask=mask)
        return x

class LSTMDecoder(nn.Module):
    def __init__(self,d_encoder=144,d_decoder=320,num_layers=1,num_classes=29):
        super(LSTMDecoder,self).__init__()
        self.lstm=nn.LSTM(input_size=d_encoder,hidden_size=d_decoder,num_layers=num_layers,batch_first=True)
        self.linear=nn.Linear(d_decoder,num_classes)
    def forward(self,x):
        x,_=self.lstm(x)
        logits=self.linear(x)
        return logits