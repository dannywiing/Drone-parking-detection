
import torch
import torchvision.transforms as T
import torch.nn as nn

import timeit
import os

from transform_module import polys_to_rois_k5, augment_image



class Trainer:

    def __init__(self, model, train_dataset, val_dataset, device, epochs=100, learning_rate=1e-4):
        
        # hyperparameters
        self.learning_rate = learning_rate
        self.amount_epochs = epochs
        self.training_log_file = "training_log.csv"

        # initialize the model, dataset and device
        self.model = model
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        self.device = device

        # initialize the optimizer and the loss function
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.learning_rate)
        self.criterion = nn.CrossEntropyLoss().to(self.device)

    def train_rcnn(self):

        # get unique log file name for when the training is started to avoid overwriting previous logs
        training_start_time = timeit.default_timer()
        log_file_name = f"training_logs/training_log_{int(training_start_time)}.csv"

        # for every epoch
        for epoch in range(self.amount_epochs):

            # set the model to training mode
            self.model.train()
            self.device = next(self.model.parameters()).device

            total_loss = []

            accuracy = []

            start_time = timeit.default_timer()

            # iterate over all 3 batches of data
            for image, rois_lst, occupancy_lst in self.train_dataset:
                # batch loss
                self.optimizer.zero_grad()

                # for every image roi and occupancy in the picture, train the model to predict the occupancy of the roi
                for image, roi, occupancy in zip(image, rois_lst, occupancy_lst):

                    # convert the image to a tensor from the path name           
                    image = image.to(self.device, dtype=torch.float32)

                    # cnovert the python lists to tensors and move to gpu
                    roi = torch.tensor(roi, dtype=torch.float32).to(self.device)
                    occupancy = torch.tensor(occupancy, dtype=torch.long).to(self.device)

                    # apply data augmentation to the images and rois
                    image, roi = augment_image(image, roi)
                    image = T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])(image)

                    if len(image.shape) == 3:
                        image = image.unsqueeze(0)

                    # get widht and height of image
                    _, _, h, w = image.shape

                    roi_fixed_dimensions = polys_to_rois_k5(roi, w, h, device=self.device)

                    # predict the occupancy of the roi using the model
                    output = self.model.forward(image, roi_fixed_dimensions)

                    # compute the loss between the predicted occupancy and the true occupancy
                    # this is done using cross entropy loss
                    loss = self.criterion(output, occupancy)

                    # optimize the model using backpropagation
                    loss.backward()
                    total_loss += [loss.item()]

                    # compute the accuracy of the model
                    _, predicted = torch.max(output.data, 1)
                    correct = (predicted == occupancy).sum().item()
                    accuracy += [correct / occupancy.size(0)]

                self.optimizer.step()

            validation_loss, validation_accuracy = self.validate_model()

            end_time = timeit.default_timer()
            epoch_time = end_time - start_time

            

            # log the trAIning progress to a file every epoch
            os.makedirs("training_logs", exist_ok=True)
            with open (log_file_name, "a") as f:
                f.write(f"Epoch [{epoch+1}/{self.amount_epochs}], Loss: {total_loss[-1]:.4f}, Average Loss: {sum(total_loss)/len(total_loss):.4f}, Accuracy: {sum(accuracy)/len(accuracy):.4f}, Time: {epoch_time:.2f}s, Validation Loss: {validation_loss:.4f}, Validation Accuracy: {validation_accuracy:.4f}\n")

            # print the loss every 10 epoch
            if (epoch + 1) % 10 == 0:
                print(f"Epoch [{epoch+1}/{self.amount_epochs}], Loss: {total_loss[-1]:.4f}, Average Loss: {sum(total_loss)/len(total_loss):.4f}, Accuracy: {sum(accuracy)/len(accuracy):.4f}, Time: {epoch_time:.2f}s, Validation Loss: {validation_loss:.4f}, Validation Accuracy: {validation_accuracy:.4f}")
        print("Training complete.")
        print(f"Final Loss: {total_loss[-1]:.4f}, Average Loss: {sum(total_loss)/len(total_loss):.4f}, Final Accuracy: {sum(accuracy)/len(accuracy):.4f}")

    def validate_model(self):
        
        self.model.eval()

        losses = []
        accuracies = []

        for image, rois_lst, occupancy_lst in self.val_dataset:
            with torch.no_grad():
                for image, roi, occupancy in zip(image, rois_lst, occupancy_lst):

                    # convert the image to a tensor from the path name  
                    image = image.to(self.device, dtype=torch.float32)
                    image = T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])(image)
                    if len(image.shape) == 3:
                        image = image.unsqueeze(0)

                    # get widht and height of image
                    _, _, h, w = image.shape
                    # cnovert the python lists to tensors and move to gpu
                    roi = torch.tensor(roi, dtype=torch.float32).to(self.device)
                    occupancy = torch.tensor(occupancy, dtype=torch.long).to(self.device)

                    roi_fixed_dimensions = polys_to_rois_k5(roi, w, h, device=self.device)

                    # predict the occupancy of the roi using the model
                    output = self.model.forward(image, roi_fixed_dimensions)

                    # compute the loss between the predicted occupancy and the true occupancy
                    # this is done using cross entropy loss
                    loss = self.criterion(output, occupancy)

                    losses += [loss.item()]

                    # compute the accuracy of the model
                    _, predicted = torch.max(output.data, 1)
                    correct = (predicted == occupancy).sum().item()
                    accuracies += [correct / occupancy.size(0)]

        if len(losses) == 0:
            return 0.0, 0.0

        # compute the average loss and accuracy over the validation set
        average_loss = sum(losses) / len(losses)
        average_accuracy = sum(accuracies) / len(accuracies)

        return (average_loss, average_accuracy)