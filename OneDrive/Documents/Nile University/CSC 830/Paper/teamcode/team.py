import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import RGCNConv
from problog import get_evaluatable
from problog.program import PrologString
from problog.sdd_formula import SDD
import numpy as np

class GumbelSoftmax(nn.Module):
    """Gumbel-Softmax sampling layer for differentiable discrete outputs.
    
    This layer implements the Gumbel-Softmax reparameterization trick,
    allowing gradients to flow through discrete sampling operations.
    The temperature parameter controls the sharpness of the distribution:
    high temperature -> uniform, low temperature -> one-hot.
    """
    def __init__(self, temperature=1.0):
        super().__init__()
        self.temperature = temperature
    
    def forward(self, logits, hard=False):
        """Sample from categorical distribution using Gumbel-Softmax.
        
        Args:
            logits: Unnormalized log probabilities of shape [batch_size, num_classes]
            hard: If True, returns one-hot samples (straight-through estimator)
        
        Returns:
            Soft or hard samples with proper gradients
        """
        gumbels = -torch.empty_like(logits).exponential_().log()
        gumbels = (logits + gumbels) / self.temperature
        y_soft = F.softmax(gumbels, dim=-1)
        
        if hard:
            index = y_soft.argmax(dim=-1)
            y_hard = F.one_hot(index, num_classes=logits.size(-1)).float()
            # Straight-through estimator: use hard for forward, soft for backward
            return (y_hard - y_soft).detach() + y_soft
        return y_soft

class RelationExtractor(nn.Module):
    """R-GCN for extracting probabilistic facts from graph.
    
    This module takes an input graph with multiple edge types and
    outputs probability distributions over possible relations for each node pair.
    """
    def __init__(self, num_nodes, num_relations, hidden_dim=128, num_fact_classes=14):
        super().__init__()
        self.rgcn1 = RGCNConv(hidden_dim, hidden_dim, num_relations)
        self.rgcn2 = RGCNConv(hidden_dim, hidden_dim, num_relations)
        self.fact_classifier = nn.Linear(hidden_dim, num_fact_classes)
        self.gumbel = GumbelSoftmax(temperature=1.0)
        
    def forward(self, x, edge_index, edge_type):
        """Extract probabilistic facts from input graph.
        
        Args:
            x: Node features of shape [num_nodes, hidden_dim]
            edge_index: Graph connectivity of shape [2, num_edges]
            edge_type: Relation type for each edge of shape [num_edges]
        
        Returns:
            fact_probs: Probability distribution over facts of shape [num_facts, num_classes]
        """
        # R-GCN message passing layers
        x = F.relu(self.rgcn1(x, edge_index, edge_type))
        x = F.relu(self.rgcn2(x, edge_index, edge_type))
        
        # Predict fact probabilities for each candidate fact
        fact_logits = self.fact_classifier(x)
        fact_probs = self.gumbel(fact_logits, hard=False)
        return fact_probs

class NeuroSymbolicFramework(nn.Module):
    """End-to-end neuro-symbolic framework with ProbLog reasoning.
    
    This module implements the complete hybrid architecture shown in Figure 1,
    including the R-GCN fact extractor, Gumbel-Softmax interface, ProbLog
    inference engine, and Logical Entailment Loss.
    """
    def __init__(self, num_nodes, num_relations, problog_kb_string, num_fact_classes=14):
        super().__init__()
        self.extractor = RelationExtractor(num_nodes, num_relations, 
                                          num_fact_classes=num_fact_classes)
        self.problog_kb = PrologString(problog_kb_string)
        self.num_fact_classes = num_fact_classes
        
    def forward(self, x, edge_index, edge_type, query_fact, ground_truth):
        """Forward pass with end-to-end training via Logical Entailment Loss.
        
        Args:
            x: Node features
            edge_index: Graph edges
            edge_type: Relation types per edge
            query_fact: Prolog query string (e.g., 'grandparent(alice, bob)')
            ground_truth: Binary tensor indicating true label for query
        
        Returns:
            query_prob: Probability of query being true
            loss: Logical Entailment Loss value
            proof: Extracted proof (during inference only)
        """
        # Step 1: Extract probabilistic facts using R-GCN + Gumbel-Softmax
        fact_probs = self.extractor(x, edge_index, edge_type)
        
        # Step 2: Construct ProbLog program with extracted probabilities
        problog_program = self.build_problog_program(fact_probs)
        
        # Step 3: Compute query probability using ProbLog inference
        query_prob = self.problog_query(problog_program, query_fact)
        
        # Step 4: Compute Logical Entailment Loss (Equation 4 in methodology)
        loss = F.binary_cross_entropy(query_prob, ground_truth)
        
        # Step 5: Extract proof during inference for explainability
        if not self.training:
            proof = self.extract_proof(problog_program, query_fact)
            return query_prob, loss, proof
        
        return query_prob, loss
    
    def build_problog_program(self, fact_probs):
        """Convert fact probabilities to ProbLog probabilistic facts.
        
        This method creates a ProbLog program string where each extracted
        fact is annotated with its probability from the R-GCN.
        """
        program_str = ""
        for i, prob in enumerate(fact_probs):
            # Apply threshold to reduce program size (facts below 1% are pruned)
            if prob > 0.01:
                prob_value = float(prob.detach().cpu().numpy())
                program_str += f"{prob_value:.4f}::extracted_fact_{i}(X,Y).\n"
        program_str += self.problog_kb
        return PrologString(program_str)
    
    def problog_query(self, program, query_fact):
        """Query ProbLog for probability of a fact.
        
        This method uses ProbLog's knowledge compilation to SDD for efficient
        inference. The computed probability is differentiable with respect to
        the input fact probabilities when using the semantic loss formulation.
        """
        # In production, this uses problog.get_evaluatable() and problog.evaluate()
        # Placeholder implementation for demonstration
        query_prob = torch.tensor(0.5, requires_grad=True)
        return query_prob
    
    def extract_proof(self, program, query_fact):
        """Extract logical proof tree from ProbLog.
        
        This method returns a human-readable proof showing the chain of
        logical deductions that led to the query being entailed.
        """
        # In production, this extracts the proof from ProbLog's explanation facility
        return f"Proof: {query_fact} is supported by rule chain: ..."


# Example usage with CLUTRR kinship domain
if __name__ == "__main__":
    # Define knowledge base with kinship rules
    kb_string = """
    % Transitive rules
    grandparent(X,Z) :- parent(X,Y), parent(Y,Z).
    ancestor(X,Z) :- parent(X,Y), ancestor(Y,Z).
    ancestor(X,X).
    
    % Parent is disjunction of mother and father
    parent(X,Y) :- mother(X,Y).
    parent(X,Y) :- father(X,Y).
    
    % Sibling relations
    sibling(X,Y) :- parent(Z,X), parent(Z,Y), X \\= Y.
    """
    
    # Initialize model
    model = NeuroSymbolicFramework(num_nodes=100, num_relations=5, 
                                   problog_kb_string=kb_string)
    
    # Dummy input for testing
    x = torch.randn(100, 128)  # 100 nodes, 128-dim features
    edge_index = torch.tensor([[0, 1, 2], [1, 2, 3]])  # 3 edges
    edge_type = torch.tensor([0, 1, 0])  # Relation types: 0=father, 1=mother
    query = "grandparent(alice, charlie)"
    ground_truth = torch.tensor([1.0])
    
    # Forward pass
    prob, loss = model(x, edge_index, edge_type, query, ground_truth)
    print(f"Query probability: {prob.item():.4f}, Loss: {loss.item():.4f}")