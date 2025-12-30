import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
from collections import defaultdict
import torch
import random
import torch.nn.functional as F
import torch.nn as nn
from torch_geometric.nn import GATConv, global_mean_pool
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score
from sklearn.model_selection import train_test_split
import numpy as np
from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, precision_recall_curve
import seaborn as sns
from sklearn.svm import SVC




#Intial graph construction
def create_graph(data):
    G = nx.DiGraph()
    nodes = set(data['from'].tolist() + data['to'].tolist())
    G.add_nodes_from(nodes)
    for _, row in data.iterrows():
        G.add_edge(row['from'], row['to'], weight=row['timestamp'])
    return G

#Evaluation of affinity and and anti-affinity scorea
def calculate_affinity_and_antiaffinity_scores(G):
    antiaffinity_scores = nx.out_degree_centrality(G)
    affinity_scores = nx.eigenvector_centrality(G, max_iter=10000)
    return affinity_scores, antiaffinity_scores

#Evaluating thresholds fo affinity_threshold and antiaffinity_threshold
def average_scores(G):
    affinity_scores, antiaffinity_scores = calculate_affinity_and_antiaffinity_scores(G)

    affinity_threshold = np.mean(list(affinity_scores.values()))
    antiaffinity_threshold = np.mean(list(antiaffinity_scores.values()))

    return affinity_threshold, antiaffinity_threshold

#labeling nodes
def label_nodes(affinity_scores, antiaffinity_scores, affinity_threshold, antiaffinity_threshold):
    labels = {}
    for node in affinity_scores:
        collection_label = 'collection_normal' if affinity_scores[node] >= affinity_threshold else 'collection_abnormal'
        payment_label = 'pay_normal' if antiaffinity_scores[node] < antiaffinity_threshold else 'pay_abnormal'
        labels[node] = (collection_label, payment_label)
    return labels

#defining the random walk subgraph
def random_walk(G, start_node, num_steps=7):
    current_node = start_node
    visited_nodes = {current_node}
    for _ in range(num_steps):
        neighbors = list(G.neighbors(current_node))
        if not neighbors:
            break
        current_node = random.choice(neighbors)
        visited_nodes.add(current_node)
    return visited_nodes

#Labeling edges based on random walk subgraph
def label_edges_with_random_walk(G, num_steps=7):
    random_walk_subgraphs = defaultdict(nx.DiGraph)
    for node in G.nodes:
        walk_nodes = random_walk(G, node, num_steps)
        for u in walk_nodes:
            for v in walk_nodes:
                if G.has_edge(u, v):
                    random_walk_subgraphs[node].add_edge(u, v, weight=G[u][v]['weight'])
    return random_walk_subgraphs

#Counting edges in a random walk subgraph
def count_edges(random_walk_subgraph, label):
    count = 0
    for u, v, data in random_walk_subgraph.edges(data=True):
        if label in data:
            count += 1
    return count

#Feature extraction of nodes
def extract_features_with_random_walk(G, node, num_steps=7):
    random_walk_subgraphs = label_edges_with_random_walk(G, num_steps)
    neighbors = list(random_walk_subgraphs[node].nodes)
    
    T1 = count_edges(random_walk_subgraphs[node], label='collection_normal')
    T2 = count_edges(random_walk_subgraphs[node], label='collection_abnormal')
    T3 = count_edges(random_walk_subgraphs[node], label='pay_normal')
    T4 = count_edges(random_walk_subgraphs[node], label='pay_abnormal')
    
    node_features = [T1, T2, len(neighbors), 
                     T3, T4, len(neighbors), 
                     G.in_degree(node), G.out_degree(node)]
    return node_features

#Creating datalist for graphs and labels
def create_data_list(G_list, labels_list):
    data_list = []
    for G, labels in zip(G_list, labels_list):
        node_to_idx = {node: idx for idx, node in enumerate(G.nodes)}
        
        edge_index = torch.tensor([(node_to_idx[u], node_to_idx[v]) for u, v in G.edges], dtype=torch.long).t().contiguous()
        
        # Ensure the feature extraction outputs 8 features
        x = torch.tensor(
            [extract_features_with_random_walk(G, node) for node in G.nodes],
            dtype=torch.float
        )
        
        edge_labels = create_edge_labels(G, labels, edge_index, node_to_idx)
        
        data = Data(x=x, edge_index=edge_index, y=edge_labels)
        data_list.append(data)
    
    return data_list


#Creating edge labels either as '1' for link existence or '0' for non-existence
def create_edge_labels(G, labels, edge_index, node_to_idx):
    edge_labels = []
    for i in range(edge_index.size(1)):
        src_idx = edge_index[0][i].item()
        dst_idx = edge_index[1][i].item()
        
        src_node = list(G.nodes())[src_idx]
        dst_node = list(G.nodes())[dst_idx]

        #Link exist if either the source or destination is normal
        src_label = 1 if labels[src_node][0] == 'collection_normal' else 0
        dst_label = 1 if labels[dst_node][0] == 'collection_normal' else 0

        #src_label = 1 if labels[src_node][0] == 'pay_normal' else 0
        #dst_label = 1 if labels[dst_node][0] == 'pay_normal' else 0
        
        edge_labels.append(float(src_label or dst_label))
    
    return torch.tensor(edge_labels, dtype=torch.float)


#GAT and LSTM gate control mechanism while capturing missing information to improve link prediction
class MGLSTM(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_heads=2):
        super(MGLSTM, self).__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        
        # Remove the input transform since GAT will handle the transformation
        # self.input_transform = nn.Linear(input_dim, hidden_dim)

        # GAT layers with correct dimensions
        self.gat_input = GATConv(input_dim, hidden_dim // num_heads, heads=num_heads)
        self.gat_hidden = GATConv(hidden_dim, hidden_dim // num_heads, heads=num_heads)
        
        # Modify gate components to use correct dimensions
        #forget gate 
        self.gat_forget_x = GATConv(input_dim, hidden_dim // num_heads, heads=num_heads)
        self.gat_forget_h = GATConv(hidden_dim, hidden_dim // num_heads, heads=num_heads)

        #Input gate 
        self.gat_input_x = GATConv(input_dim, hidden_dim // num_heads, heads=num_heads)
        self.gat_input_h = GATConv(hidden_dim, hidden_dim // num_heads, heads=num_heads)

        #Output gate 
        self.gat_output_x = GATConv(input_dim, hidden_dim // num_heads, heads=num_heads)
        self.gat_output_h = GATConv(hidden_dim, hidden_dim // num_heads, heads=num_heads)

        #Candidate gate 
        self.gat_candidate_x = GATConv(input_dim, hidden_dim // num_heads, heads=num_heads)
        self.gat_candidate_h = GATConv(hidden_dim, hidden_dim // num_heads, heads=num_heads)
        
        # Linear layers for missing information prediction
        self.W_gamma1 = nn.Linear(hidden_dim, hidden_dim)
        self.W_gamma2 = nn.Linear(hidden_dim, hidden_dim)
        self.W_beta1 = nn.Linear(hidden_dim, hidden_dim)
        self.W_beta2 = nn.Linear(hidden_dim, hidden_dim)

    #predicting missing information
    def predict_missing_info(self, h_v, h_N_v):
        gamma = torch.tanh(self.W_gamma1(h_v) + self.W_gamma2(h_N_v))
        beta = torch.tanh(self.W_beta1(h_v) + self.W_beta2(h_N_v))
        r = torch.zeros_like(h_v)
        r_v = (gamma + 1) * r + beta
        m_v = h_v + r_v - h_N_v
        return m_v

    def forward(self, x, edge_index, h_c, batch=None):
        # Remove the input transform
        if h_c is None:
            h, c = (torch.zeros(x.size(0), self.hidden_dim, device=x.device),
                   torch.zeros(x.size(0), self.hidden_dim, device=x.device))
        else:
            h, c = h_c

        # Process hidden state
        h_N = self.gat_hidden(h, edge_index)
        m = self.predict_missing_info(h, h_N)
        h_N = h_N + m

        # Gate computations with dimension adjustments
        f = torch.sigmoid(
            self.gat_forget_x(x, edge_index).view(-1, self.hidden_dim) + 
            self.gat_forget_h(h_N, edge_index).view(-1, self.hidden_dim)
        )

        i = torch.sigmoid(
            self.gat_input_x(x, edge_index).view(-1, self.hidden_dim) + 
            self.gat_input_h(h_N, edge_index).view(-1, self.hidden_dim)
        )

        c_tilde = torch.tanh(
            self.gat_candidate_x(x, edge_index).view(-1, self.hidden_dim) + 
            self.gat_candidate_h(h_N, edge_index).view(-1, self.hidden_dim)
        )

        # Update cell state
        c_new = f * c + i * c_tilde

        o = torch.sigmoid(
            self.gat_output_x(x, edge_index).view(-1, self.hidden_dim) + 
            self.gat_output_h(h_N, edge_index).view(-1, self.hidden_dim)
        )

        # New hidden state
        h_new = o * torch.tanh(c_new)
        
        return h_new, c_new
'''
class TwoLayerSVMEdgeClassifier:
    def __init__(self):
        self.svm1 = SVC(kernel='rbf', C=1.0, gamma='auto', probability=True)
        self.svm2 = SVC(kernel='rbf', C=1.0, gamma='auto', probability=True)

    def fit(self, edge_embeddings, targets):
        self.svm1.fit(edge_embeddings, targets)
        train_predictions_svm1 = self.svm1.predict(edge_embeddings)
        self.svm2.fit(np.column_stack((edge_embeddings, train_predictions_svm1)), targets)

    def predict(self, edge_embeddings):
        predictions_svm1 = self.svm1.predict(edge_embeddings)
        predictions_svm2 = self.svm2.predict(np.column_stack((edge_embeddings, predictions_svm1)))
        return predictions_svm2

    def predict_proba(self, edge_embeddings):
        return self.svm2.predict_proba(np.column_stack((edge_embeddings, self.svm1.predict(edge_embeddings))))[:, 1]
'''
'''
class TwoLayerSVMEdgeClassifier():
    def __init__(self):
        self.model = SVC(probability=True)  # Enable probability estimates for ROC AUC calculation

    def fit(self, edge_embeddings, targets):
        self.model.fit(edge_embeddings, targets)

    def predict(self, edge_embeddings):
        return self.model.predict(edge_embeddings)

    def predict_proba(self, edge_embeddings):
        return self.model.predict_proba(edge_embeddings)[:, 1]  # Return probabilities for the positive class
'''
'''
#Edge classifer based on MLP approach for enhanced link prediction
class EdgeClassifier(nn.Module):
    def __init__(self, node_embedding_dim, dropout=0.1):
        super(EdgeClassifier, self).__init__()
        edge_embedding_dim = 2 * node_embedding_dim
        
        #Two layer mlp
        self.mlp = nn.Sequential(
            nn.Linear(edge_embedding_dim, edge_embedding_dim // 2),
            nn.ReLU(),
            nn.Linear(edge_embedding_dim // 2, 1),
            nn.Sigmoid()
        )

    def forward(self, edge_embeddings):
        return self.mlp(edge_embeddings)
'''
#One-layer MLP-based classifier
class EdgeClassifier(nn.Module):
    def __init__(self, node_embedding_dim, dropout=0.1):
        super(EdgeClassifier, self).__init__()
        edge_embedding_dim = 2 * node_embedding_dim
        self.mlp = nn.Sequential(
            nn.Linear(edge_embedding_dim, 1),  # Single linear layer
            nn.Sigmoid()                       # Sigmoid activation
        )

    def forward(self, edge_embeddings):
        return self.mlp(edge_embeddings)

#Enhanced temporal graph network for creating edge embeddings
class EnhancedTemporalGraphNetwork(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_layers=2):
        super(EnhancedTemporalGraphNetwork, self).__init__()
        self.mglstm = MGLSTM(input_dim, hidden_dim)
        self.num_layers = num_layers
        self.edge_classifier = EdgeClassifier(hidden_dim)

    def create_edge_embeddings(self, node_embeddings, edge_index):
        if isinstance(node_embeddings, tuple):
            node_embeddings = node_embeddings[0]
        src_embeddings = node_embeddings[edge_index[0]]
        dst_embeddings = node_embeddings[edge_index[1]]
        edge_embeddings = torch.cat([src_embeddings, dst_embeddings], dim=1)
        return edge_embeddings

    def forward(self, x, edge_index, batch=None):
        h = None
        for _ in range(self.num_layers):
            h, c = self.mglstm(x, edge_index, h, batch)
            h = (h, c)

        edge_embeddings = self.create_edge_embeddings(h[0], edge_index)
        edge_predictions = self.edge_classifier(edge_embeddings)
        
        return edge_predictions, h
    

#Evaluating weighted cross entropy loss during training for enhanced link prediction
def weighted_cross_entropy_loss(predictions, targets, pos_weight):
    epsilon = 1e-7
    predictions = torch.clamp(predictions, epsilon, 1 - epsilon)
    loss = -(pos_weight * targets * torch.log(predictions) + (1 - targets) * torch.log(1 - predictions))
    return loss.mean()

'''
def train_model(model, train_loader, epochs=10):
    model.train()
    all_edge_embeddings = []
    all_labels = []

    for epoch in range(epochs):
        for data in train_loader:
            edge_embeddings, _ = model(data.x, data.edge_index, data.batch)
            all_edge_embeddings.append(edge_embeddings.detach().cpu().numpy())
            all_labels.append(data.y.cpu().numpy())

    all_edge_embeddings = np.concatenate(all_edge_embeddings)
    all_labels = np.concatenate(all_labels)

    model.edge_classifier.fit(all_edge_embeddings, all_labels)
    print(f'Model trained for {epochs} epochs using two-layer SVM.')

    return model
'''

#Training the model
def train_model(model, train_loader, epochs=300, learning_rate=0.0001):
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    model.train()
    
    for epoch in range(epochs):
        for data in train_loader:
            optimizer.zero_grad()
            edge_predictions, _ = model(data.x, data.edge_index, data.batch)
            loss = weighted_cross_entropy_loss(edge_predictions, data.y, pos_weight=1.0)
            loss.backward()
            optimizer.step()
        print(f'Epoch {epoch+1}/{epochs}, Loss: {loss.item():.4f}')
    
    return model


#Model Evaluation using AUC, Precision, Recall and F1-score
def evaluate_model(model, loader):
    model.eval()
    all_predictions = []
    all_labels = []
    
    with torch.no_grad():
        for batch in loader:
            edge_predictions, _ = model(batch.x, batch.edge_index, batch.batch)
            all_predictions.append(edge_predictions.squeeze().cpu().numpy())
            all_labels.append(batch.y.cpu().numpy())
    
    all_predictions = np.concatenate(all_predictions)
    all_labels = np.concatenate(all_labels)
    
    binary_preds = (all_predictions > 0.5).astype(int)

    auc_score = roc_auc_score(all_labels, all_predictions)
    precision = precision_score(all_labels, binary_preds)
    recall = recall_score(all_labels, binary_preds)
    f1 = f1_score(all_labels, binary_preds)

    cm = confusion_matrix(all_labels, binary_preds)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=["Normal", "Abnormal"], yticklabels=["Normal", "Abnormal"])
    plt.xlabel("Predicted", fontsize=22)
    plt.ylabel("True", fontsize=22)
    plt.title("Confusion Matrix of BOTC Dataset", fontsize=22)
    plt.xticks(fontsize=18)
    plt.yticks(fontsize=18)
    plt.show()

    fpr, tpr, _ = roc_curve(all_labels, all_predictions)
    plt.figure(figsize=(10, 8))
    plt.plot(fpr, tpr, label=f"AUC = {auc_score:.4f}")
    plt.plot([0, 1], [0, 1], linestyle='--', color='gray')
    plt.xlabel("False Positive Rate", fontsize=22)
    plt.ylabel("True Positive Rate", fontsize=22)
    plt.title("ROC Curve", fontsize=22)
    plt.xticks(fontsize=18)
    plt.yticks(fontsize=18)
    plt.legend(loc="lower right")
    plt.grid()
    plt.show()

    precision_vals, recall_vals, _ = precision_recall_curve(all_labels, all_predictions)
    plt.figure(figsize=(10, 8))
    plt.plot(recall_vals, precision_vals, color='purple')
    plt.xlabel("Recall", fontsize=22)
    plt.ylabel("Precision", fontsize=22)
    plt.title("Precision-Recall Curve", fontsize=22)
    plt.xticks(fontsize=18)
    plt.yticks(fontsize=18)
    plt.grid()
    plt.show()

    return auc_score, precision, recall, f1

#defining Main method
def main():
    # Load the dataset G:\Ansu_Badjie_PhD\windows\E_drive\ansu\ERC20-stablecoins
    file_path = 'combined_data_erc721.csv'
    data = pd.read_csv(file_path, nrows= 100000)

    # Convert timestamp to datetime
    data['timestamp'] = pd.to_datetime(data['timestamp'], unit='s')

    # Sort data by timestamp
    data = data.sort_values(by='timestamp')

    # Split data into 31-day time slices
    data['time_slice'] = (data['timestamp'] - data['timestamp'].min()).dt.days // 31

    # Combine the last few sparse time slices into a single time slice
    threshold = 20  
    time_slice_counts = data['time_slice'].value_counts()
    sparse_time_slices = time_slice_counts[time_slice_counts < threshold].index.tolist()

    if sparse_time_slices:
        combined_time_slice = max(data['time_slice']) + 1  
        data.loc[data['time_slice'].isin(sparse_time_slices), 'time_slice'] = combined_time_slice

    data['time_slice'] = data['time_slice'].astype(int)
    new_time_slice_counts = data['time_slice'].value_counts().sort_index()
    print(new_time_slice_counts)
    
    G_list = []
    labels_list = []

    #Contstructing subgraphs based on time-slice, scores computation, and labeling
    for time_slice in data['time_slice'].unique():
        slice_data = data[data['time_slice'] == time_slice]
        G = create_graph(slice_data)
        affinity_scores, antiaffinity_scores = calculate_affinity_and_antiaffinity_scores(G)
        affinity_threshold, antiaffinity_threshold = average_scores(G)
        labels = label_nodes(affinity_scores, antiaffinity_scores, affinity_threshold, antiaffinity_threshold)
        G_list.append(G)
        labels_list.append(labels)
    
    if len(G_list) > 2:
        train_G, temp_G, train_labels, temp_labels = train_test_split(G_list, labels_list, test_size=0.4, shuffle=False)
        val_G, test_G, val_labels, test_labels = train_test_split(temp_G, temp_labels, test_size=0.4, shuffle=False)
    else:
        train_G, train_labels = G_list, labels_list
        val_G, val_labels, test_G, test_labels = [], [], [], []
    
    train_data_list = create_data_list(train_G, train_labels)
    val_data_list = create_data_list(val_G, val_labels) if val_G else []
    test_data_list = create_data_list(test_G, test_labels) if test_G else []
    
    train_loader = DataLoader(train_data_list, batch_size=16, shuffle=True)
    val_loader = DataLoader(val_data_list, batch_size=16, shuffle=False) if val_data_list else None
    test_loader = DataLoader(test_data_list, batch_size=16, shuffle=False) if test_data_list else None
    
    # Initialize and train model
    model = EnhancedTemporalGraphNetwork(
        input_dim=8,  # Ensure this matches your feature size
        hidden_dim=16,
        num_layers=2
    )
    
    trained_model = train_model(model, train_loader)
    
    if test_loader:
        test_auc, precision, recall, f1 = evaluate_model(trained_model, test_loader)
        print(f"Test AUC: {test_auc:.4f}")
        print(f"Precision: {precision}")
        print(f"Recall: {recall}")
        print(f"F1-score: {f1}")
    else:
        print("Not enough data to create a test set.")
    
    return trained_model

if __name__ == "__main__":
    trained_model = main()
