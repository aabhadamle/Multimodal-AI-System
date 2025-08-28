import chromadb
from chromadb.utils.embedding_functions import OpenCLIPEmbeddingFunction
from chromadb.utils.data_loaders import ImageLoader
from matplotlib import pyplot as plt


chroma_client = chromadb.PersistentClient(path="./data/chroma.db")

image_loader = ImageLoader()

embedding_function = OpenCLIPEmbeddingFunction()

collection = chroma_client.get_or_create_collection(
    "multimodal_collection",
    embedding_function=embedding_function,
    data_loader=image_loader,
)


collection.add(
    ids=["1","2","3","4","5","6","7","8","9","10","11","12","13","14","15","16","17","18","19","20","21","22","23","24","25", "26","27","28","29","30","31","32","33","34"],
    
    uris=[
        "D:\\CDAC PGDAI\\Final Project\\CogniAssist\\image_search\\Perceptron.png",
        "D:\\CDAC PGDAI\\Final Project\\CogniAssist\\image_search\\Feedforward_neural_network.png",
        "D:\\CDAC PGDAI\\Final Project\\CogniAssist\\image_search\\Multilayer_perceptron.png",
        "D:\\CDAC PGDAI\\Final Project\\CogniAssist\\image_search\\Convolutional_neural_network.png",
        "D:\\CDAC PGDAI\\Final Project\\CogniAssist\\image_search\\LeNet-5.png",
        "D:\\CDAC PGDAI\\Final Project\\CogniAssist\\image_search\\AlexNet.png",
        "D:\\CDAC PGDAI\\Final Project\\CogniAssist\\image_search\\VGG.png",
        "D:\\CDAC PGDAI\\Final Project\\CogniAssist\\image_search\\ResNet.png",
        "D:\\CDAC PGDAI\\Final Project\\CogniAssist\\image_search\\Inception.png",
        "D:\\CDAC PGDAI\\Final Project\\CogniAssist\\image_search\\DenseNet.png",
        "D:\\CDAC PGDAI\\Final Project\\CogniAssist\\image_search\\MobileNet.png",
        "D:\\CDAC PGDAI\\Final Project\\CogniAssist\\image_search\\EfficientNet.png",
        "D:\\CDAC PGDAI\\Final Project\\CogniAssist\\image_search\\SqueezeNet.png",
        "D:\\CDAC PGDAI\\Final Project\\CogniAssist\\image_search\\Transformer.png",
        "D:\\CDAC PGDAI\\Final Project\\CogniAssist\\image_search\\BERT.png",
        "D:\\CDAC PGDAI\\Final Project\\CogniAssist\\image_search\\GPT.png",
        "D:\\CDAC PGDAI\\Final Project\\CogniAssist\\image_search\\AlphaFold.png",
        "D:\\CDAC PGDAI\\Final Project\\CogniAssist\\image_search\\Attention_is_all_you_need.png",
        "D:\\CDAC PGDAI\\Final Project\\CogniAssist\\image_search\\Deep_belief_network.png",
        "D:\\CDAC PGDAI\\Final Project\\CogniAssist\\image_search\\ENAS.png",
        "D:\\CDAC PGDAI\\Final Project\\CogniAssist\\image_search\\Graph_convolutional_network.png",
        "D:\\CDAC PGDAI\\Final Project\\CogniAssist\\image_search\\Graph_neural_network.png",
        "D:\\CDAC PGDAI\\Final Project\\CogniAssist\\image_search\\Hopfield_network.png",
        "D:\\CDAC PGDAI\\Final Project\\CogniAssist\\image_search\\NASNet.png",
        "D:\\CDAC PGDAI\\Final Project\\CogniAssist\\image_search\\Recurrent_neural_network.png",
        "D:\\CDAC PGDAI\\Final Project\\CogniAssist\\image_search\\LSTM.png",
        "D:\\CDAC PGDAI\\Final Project\\CogniAssist\\image_search\\GRU.png",
        "D:\\CDAC PGDAI\\Final Project\\CogniAssist\\image_search\\Attention_(machine_learning).png",
        "D:\\CDAC PGDAI\\Final Project\\CogniAssist\\image_search\\U-Net.png",
        "D:\\CDAC PGDAI\\Final Project\\CogniAssist\\image_search\\Autoencoder.png",
        "D:\\CDAC PGDAI\\Final Project\\CogniAssist\\image_search\\Variational_autoencoder.png",
        "D:\\CDAC PGDAI\\Final Project\\CogniAssist\\image_search\\GAN.png",
        "D:\\CDAC PGDAI\\Final Project\\CogniAssist\\image_search\\StyleGAN.png",
        "D:\\CDAC PGDAI\\Final Project\\CogniAssist\\image_search\\WaveNet.png"
        ],

    metadatas=[{"category": "Perceptron"},{"category": "Feedforward neural network"},{"category": "Multilayer perceptron"},{"category": "Convolutional neural network"},{"category": "LeNet-5"},{"category": "AlexNet"},{"category": "VGG"},{"category": "ResNet"},{"category": "Inception"},{"category": "DenseNet"},{"category": "MobileNet"},{"category": "EfficientNet"},{"category": "SqueezeNet"},{"category": "Transformer"},{"category": "BERT"},{"category": "GPT"},{"category": "Alphafold"},{"category": "Attention is all you need"},{"category": "Deep belief network"},{"category": "ENAS"},{"category": "Graph convolutional network"},{"category": "Graph neural network"},{"category": "Hopfield network"},{"category": "NASNet"},{"category": "Recurrent neural network"},{"category": "LSTM"},{"category": "GRU"},{"category": "Attention (machine learning)"},{"category": "U-Net"},{"category": "Autoencoder"},{"category": "Variational autoencoder"},{"category": "GAN"},{"category": "StyleGAN"},{"category": "WaveNet"}], 
)

#print(collection.count()) 

def print_query_results(query_list: list):
    query_results = search_query_results(query_list)
    # result_count = len(query_results["ids"][0])

    for i in range(len(query_list)):
        # print(f"Results for query: {query_list[i]}")

        for j in range(0, 1):
            id = query_results["ids"][i][j]
            distance = query_results["distances"][i][j]
            data = query_results["data"][i][j]
            document = query_results["documents"][i][j]
            metadata = query_results["metadatas"][i][j]
            uri = query_results["uris"][i][j]

    return data

def search_query_results(query_list):
    # query_texts = ["carrots", "lion"]
    query_results = collection.query(
    query_texts = query_list,
    n_results=2,
    include=["documents", "distances", "metadatas", "data", "uris"],
    )
    return query_results



