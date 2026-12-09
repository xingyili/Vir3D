import torch
import torch.nn as nn
from torch.nn import functional as F
from torch_scatter import scatter_mean
from torch_geometric.nn import TransformerConv
import pickle
from models.feature_extractor.get_geo_feature import get_geo_feat

class EdgeMLP(nn.Module):
    """
    define MLP operation for edge updates
    """
    def __init__(self, num_hidden, dropout=0.2):
        super(EdgeMLP, self).__init__()
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.BatchNorm1d(num_hidden)
        self.W11 = nn.Linear(3*num_hidden, num_hidden, bias=True)
        self.W12 = nn.Linear(num_hidden, num_hidden, bias=True)
        self.act = torch.nn.GELU()

    def forward(self, h_V, edge_index, h_E, is_important = None, scale = 1.0):
        src_idx = edge_index[0]
        dst_idx = edge_index[1]
        h_EV = torch.cat([h_V[src_idx], h_E, h_V[dst_idx]], dim=-1)
        h_message = self.W12(self.act(self.W11(h_EV)))
        if is_important is not None:
            weight = 1.0 + is_important[src_idx].float() * (scale - 1) 
            h_message = h_message * weight.unsqueeze(-1)
        h_E = self.norm(h_E + self.dropout(h_message))
        return h_E

class Context(nn.Module):
    def __init__(self, num_hidden):
        super(Context, self).__init__()

        self.V_MLP_g = nn.Sequential(
                                nn.Linear(num_hidden,num_hidden),
                                nn.ReLU(),
                                nn.Linear(num_hidden,num_hidden),
                                nn.Sigmoid()
                                )

    def forward(self, h_V, batch_id):
        c_V = scatter_mean(h_V, batch_id, dim=0) # Average the node characteristics in each protein (graph)， full context up and down feature,(1, hidden_dim)
        h_V = h_V * self.V_MLP_g(c_V[batch_id]) # c_V[batch_id]，dim：(N, hidden_dim)
        return h_V

class GNNLayer(nn.Module):
    """
    define GNN layer for subsequent computations
    """
    def __init__(self, num_hidden, dropout=0.2, num_heads=4):
        super(GNNLayer, self).__init__()
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.ModuleList([nn.LayerNorm(num_hidden) for _ in range(2)])

        self.attention = TransformerConv(in_channels=num_hidden, out_channels=int(num_hidden / num_heads), heads=num_heads, dropout = dropout, edge_dim = num_hidden, root_weight=False)
        self.PositionWiseFeedForward = nn.Sequential(
            nn.Linear(num_hidden, num_hidden*4),
            nn.ReLU(),
            nn.Linear(num_hidden*4, num_hidden)
        ) # FeedForward layer
        self.edge_update = EdgeMLP(num_hidden, dropout)
        self.context = Context(num_hidden)

    def forward(self, h_V, edge_index, h_E, batch_id, is_important = None, scale = 1.0, return_attention_weight = False):
        dh, attn_weights = self.attention(h_V, edge_index, h_E, return_attention_weights = return_attention_weight)
        mean_attn = torch.mean(attn_weights[1], dim=-1)
        h_V = self.norm[0](h_V + self.dropout(dh))
        # Position-wise feedforward
        dh = self.PositionWiseFeedForward(h_V)
        h_V = self.norm[1](h_V + self.dropout(dh))

        # update edge
        h_E = self.edge_update(h_V, edge_index, h_E, is_important, scale)

        # context node update
        h_V = self.context(h_V, batch_id)

        return h_V, h_E, None

class Graph_encoder(nn.Module):
    """
    construct the graph encoder module
    """
    def __init__(self, node_in_dim, edge_in_dim, hidden_dim,
                 seq_in=False, num_layers=4, drop_rate=0.2):
        super(Graph_encoder, self).__init__()

        self.seq_in = seq_in
        if self.seq_in:
            self.W_s = nn.Embedding(20, 20) # nn.Embedding() is an embedding layer for transforming sparse category-based data into dense vector representations
            node_in_dim += 20
        
        self.node_embedding = nn.Linear(node_in_dim, hidden_dim, bias=True)
        self.edge_embedding = nn.Linear(edge_in_dim, hidden_dim, bias=True)
        self.norm_nodes = nn.BatchNorm1d(hidden_dim)
        self.norm_edges = nn.BatchNorm1d(hidden_dim)
        
        self.W_v = nn.Linear(hidden_dim, hidden_dim, bias=True)
        self.W_e = nn.Linear(hidden_dim, hidden_dim, bias=True)
        self.important_embedding = nn.Embedding(11, hidden_dim)
        self.layers = nn.ModuleList(
                GNNLayer(num_hidden=hidden_dim, dropout=drop_rate, num_heads=4)
            for _ in range(num_layers))


    def forward(self, h_V, edge_index, h_E, seq, batch_id, is_important = None, scale = 1.0, important_site_labels = None, return_attention_weight = True):
        if self.seq_in and seq is not None:
            seq = self.W_s(seq)
            h_V = torch.cat([h_V, seq], dim=-1)

        h_V = self.W_v(self.norm_nodes(self.node_embedding(h_V)))
        h_E = self.W_e(self.norm_edges(self.edge_embedding(h_E)))

        for layer in self.layers:
            h_V, h_E, _ = layer(h_V, edge_index, h_E, batch_id, is_important, scale, return_attention_weight = return_attention_weight)
        
        return h_V, None

# geometric graph learning 
class Geometric_GL(nn.Module):
    '''
    const
    '''
    def __init__(self, node_input_prot_dim, node_input_geo_dim, fusion_embed_dim, node_num, edge_input_dim, hidden_dim, num_layers, dropout, augment_eps, output_dim = 1, use_sites_encoding = False):
        super(Geometric_GL, self).__init__()
        self.augment_eps = augment_eps # Data Enhancement Parameters
        self.fusion_embed_dim = fusion_embed_dim
        self.seq_len = node_num
        self.use_site_encoding = use_sites_encoding

        self.geo_embedding = nn.Linear(node_input_geo_dim, fusion_embed_dim, bias=True)
        self.important_embedding = nn.Embedding(11, hidden_dim)
        self.Graph_encoder = Graph_encoder(node_in_dim=fusion_embed_dim, edge_in_dim=edge_input_dim, hidden_dim=hidden_dim, seq_in=False, num_layers=num_layers, drop_rate=dropout) # seq_in=False indicates that sequence embedding is not enabled and that sequence embedding may be uniquely hot coded
        self.site_importance = nn.Linear(hidden_dim, 1, bias=False)
        self.protein_projection = nn.Linear(hidden_dim, 64)

    # 只使用结构且全序列，把序列特征删掉了
    def forward(self, edge_index, return_attention_weight=True, **kwargs):
        X = kwargs.get('X', None)
        seq = kwargs.get('seq', None)
        batch_id = kwargs.get('batch_id', None)
        important_sites = kwargs.get('important_sites', 'None')
        scale = kwargs.get('scale', 'None')
        important_site_labels = None
        mask = kwargs.get('mask', 'None')

        # Data augmentation
        if self.training and self.augment_eps > 0:
            X = X + self.augment_eps * torch.randn_like(X) # add random noise
        # get the geometric features
        h_V_geo, h_E = get_geo_feat(X, edge_index)
        # gap'structure feature set 0
        h_V_geo[seq == 100] = 0
        
        # mask node
        background = h_V_geo.mean(dim=0, keepdim=True)
        if mask is not None:
            mask_indices = torch.arange(0, int(h_V_geo.shape[0]/self.seq_len), device=h_V_geo.device) * (304 if self.seq_len == 304 else 317) + mask
            h_V_geo[mask_indices] = background 
        h_V_geo = self.geo_embedding(h_V_geo)

        important_site_labels, is_important = None, None
        h_V_geo, _ = self.Graph_encoder(h_V_geo, edge_index, h_E, seq, batch_id, is_important, scale, return_attention_weight = return_attention_weight) # [num_residue, hidden_dim]

        # mask node
        background = h_V_geo.mean(dim=0, keepdim=True)
        if mask is not None:
            mask_indices = torch.arange(0, int(h_V_geo.shape[0]/self.seq_len), device=h_V_geo.device) * (304 if self.seq_len == 304 else 317) + mask
            h_V_geo[mask_indices] = background
            
        # Learn a normalized importance weight for every residue, then pool
        # residue embeddings into one protein embedding.
        residue_scores = self.site_importance(h_V_geo).squeeze(-1)
        residue_scores = residue_scores.reshape(-1, self.seq_len)
        residue_weights = torch.softmax(residue_scores, dim=1)
        h_V_geo = h_V_geo.reshape(-1, self.seq_len, h_V_geo.shape[-1])
        protein_embedding = torch.sum(h_V_geo * residue_weights.unsqueeze(-1), dim=1)
        protein_embedding = self.protein_projection(protein_embedding)

        if return_attention_weight:
            per_node_importance = residue_weights.mean(dim=0)
        else:
            per_node_importance = None

        return protein_embedding, per_node_importance

class Regression(nn.Module):
    def __init__(self, node_num, node_input_prot_dim, node_input_geo_dim, fusion_embed_dim, edge_input_dim, hidden_dim, num_layers, dropout, augment_eps, scale = 1.0):
        super(Regression, self).__init__()
        self.hidden_dim = hidden_dim
        self.scale = scale
        self.single_virus_encoder = Geometric_GL(node_input_prot_dim, node_input_geo_dim, fusion_embed_dim, node_num, edge_input_dim, hidden_dim, num_layers, dropout, augment_eps)
        self.d_num = 64
        self.fc1 = nn.Linear(self.d_num, hidden_dim, bias=True) # The first item is the name of the layer（which is used for use this module）, which is a flexible way to adjust the number of layers in the network.
        self.fc2 = nn.Linear(hidden_dim, 1, bias=True)
        self.bn1 = nn.BatchNorm1d(hidden_dim)
        self.relu = nn.ReLU()
        # Modified by zhouchunyan for model 7: 2025-03-26-16:53:46
        self.cross_attn = nn.TransformerEncoderLayer(d_model=self.d_num, nhead=16)

        # Initialization
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p) # Xavier uniform initialization of parameters (i.e., weights) with dimensions greater than 1
    
    def forward(self, virus1, virus2, mask_1 = None, mask_2 = None, return_attention_weight = True):
        virus1_encoding, virus1_per_node_importance = self.single_virus_encoder(edge_index = virus1.edge_index, X = virus1.X, seq = virus1.seq, batch_id = virus1.batch, important_sites = virus1.important_sites, important_site_labels = virus1.important_site_labels, scale = self.scale, mask = mask_1, return_attention_weight = return_attention_weight)
        virus2_encoding, virus2_per_node_importance = self.single_virus_encoder(edge_index = virus2.edge_index, X = virus2.X, seq = virus2.seq, batch_id = virus2.batch, important_sites = virus2.important_sites, important_site_labels = virus2.important_site_labels, scale = self.scale, mask = mask_2, return_attention_weight = return_attention_weight)

        # 自注意力
        combined = self.cross_attn(torch.stack([virus1_encoding, virus2_encoding]))
        combined_features = combined[1] - combined[0]

        x = self.bn1(self.relu(self.fc1(combined_features)))
        x = self.fc2(x)

        output = x
        if return_attention_weight:
            return output, virus1_per_node_importance, virus2_per_node_importance
        else:
            return output, None, None
