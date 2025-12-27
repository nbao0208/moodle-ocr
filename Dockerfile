# Sử dụng base image Python chính thức (nhẹ, đủ cho Flask)
FROM python:3.9-slim

# Thiết lập working directory
WORKDIR /app

# Cài dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy mã nguồn
COPY . .

# Expose port (Flask app của bạn)
EXPOSE 5000

# Chạy app — nhớ host='0.0.0.0'
CMD ["python", "app.py"]