# Rust Neural Network

这是以 CPU 和 Rust 为核心的神经网络。

当下既有聊天机器人巨头，又有蒸蒸日上的 Rust 以安全可靠的名义作用在 CPU 上。

也像 FreeBSD 的佳话，以固定而又少量的开发者维护者着一个优秀的健壮的操作系统。

天时地利人和，本项目初衷绕过 GPU 和 CUDA ，减轻被支配的焦虑。

## MNIST Dataset Reader

This project currently reads the MNIST handwritten digit dataset.

- Training images: 60,000
- Image dimensions: 28 × 28
- Input features: 784
- Labels: 0–9

### Latest Run

<!-- MNIST-RESULTS-START -->
```text
MNIST Dataset Loaded!
Images: 60000
Labels: 60000
Image size: 28 x 28

First image label: 5

                            
                            
                            
                            
                            
                ==* +@%=    
        ..-+*%%%%%#*%%*:    
       .%%%%%%%%%%-::..     
        #%%%%%**%%          
        :+-%%#  .+          
           +%-              
           =%*              
            *%:             
            .%#+-           
             :%%%=          
              .*%%+         
                -%%*        
                 %%%:       
              .=*%%#        
            .+%%%%%*        
           =#%%%%#:         
         :#%%%%*:           
       *#%%%%*:             
    .*#%%%%%=               
    =%%%#==                 
                            
                            
                            

Image successfully decoded!
```
<!-- MNIST-RESULTS-END -->

## Roadmap

- [x] XOR neural network
- [x] MNIST dataset reader
- [ ] Matrix operations in Rust
- [ ] Neural network implementation
- [ ] Backpropagation
- [ ] CPU-based MNIST training
- [ ] Accuracy evaluation
