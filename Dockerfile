FROM python:3.9-slim

# Set the working directory in the container
WORKDIR /app

# Copy the requirements file to the container
COPY requirements.txt .

# Install dependencies inside the container
RUN pip install --no-cache-dir -r requirements.txt
# Copy the rest of your application code into the container
COPY . .

# Expose the port that your app will run on (if applicable)
EXPOSE 5000

# Set the default command to run your Python app
CMD ["/bin/bash"]



